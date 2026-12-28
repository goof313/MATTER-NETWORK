//! The light RPC: what the website, the wallet and miners talk to.
//!
//! HTTP and JSON, read-mostly. Every read goes through the service's single
//! chain task, so the RPC never holds a lock on consensus and never sees a
//! half-applied block.
//!
//! No consensus type derives a serde implementation. Every response here is
//! built field by field, deliberately, because a type that can be serialised two
//! ways is a type that will eventually be hashed the wrong way. JSON is for
//! talking to browsers; the canonical encoding is for the chain.
//!
//! Binds to localhost by default. Submitting a transaction or a block is a
//! write, and a node that accepts writes from the whole internet without a
//! reverse proxy in front of it is a node with a problem.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use matter_core::codec::Canonical;
use matter_core::hash::{hex, unhex, Hash32};
use matter_core::keys::Address;
use matter_core::{params, Block, Tx};
use matter_p2p::chain::ChainView;
use matter_p2p::Service;
use serde_json::{json, Value};

use crate::swarm::Assessment;
use crate::{DiskKv, NodeChain};

type Svc = Arc<Service<NodeChain<DiskKv>>>;

#[derive(Clone)]
pub struct Api {
    svc: Svc,
    /// The swarm's current best finding, as the background pass last left it.
    best: Arc<Mutex<Option<Assessment>>>,
    /// Needed to re-train a submitted nano. Verification is one training, which
    /// is the whole point of Proof of Training: a miner may try millions, a
    /// verifier repeats exactly one.
    datasets: Arc<Mutex<crate::Datasets>>,
}

/// An error the caller can act on, rather than a bare status code.
struct ApiErr(StatusCode, String);

impl IntoResponse for ApiErr {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

fn gone() -> ApiErr {
    ApiErr(StatusCode::SERVICE_UNAVAILABLE, "the node is shutting down".into())
}

fn bad(msg: impl Into<String>) -> ApiErr {
    ApiErr(StatusCode::BAD_REQUEST, msg.into())
}

type ApiResult = Result<Json<Value>, ApiErr>;

pub fn router(svc: Svc, best: Arc<Mutex<Option<Assessment>>>, datasets: Arc<Mutex<crate::Datasets>>) -> Router {
    Router::new()
        .route("/v1/status", get(status))
        .route("/v1/task", get(task))
        .route("/v1/book", get(book))
        .route("/v1/swarm", get(swarm))
        .route("/v1/account/{address}", get(account))
        .route("/v1/history/{address}", get(history))
        .route("/v1/tx", post(submit_tx))
        .route("/v1/work", get(work))
        .route("/v1/submit", post(submit_block))
        .route("/v1/submit-work", post(submit_work))
        .with_state(Api { svc, best, datasets })
}

/// Serve until the process ends.
pub async fn serve(
    addr: SocketAddr,
    svc: Svc,
    best: Arc<Mutex<Option<Assessment>>>,
    datasets: Arc<Mutex<crate::Datasets>>,
) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, with_cors(router(svc, best, datasets))).await
}

/// Which sites' pages may hand this node a signed transaction.
///
/// Reading is open to every site (see [`with_cors`]); writing is not. The one
/// write a web page is allowed to make is `POST /v1/tx`, because a transaction
/// arrives already signed: all a page can do with it is pass on something the
/// wallet's owner chose to sign, and it cannot forge one. Blocks and mined work
/// (`/v1/submit`, `/v1/submit-work`) stay out of reach of browsers entirely.
const TX_SITES: &[&str] = &[
    "https://lifecompute.ai",
    "https://www.lifecompute.ai",
    // The site served from a developer's own machine.
    "http://localhost:8080",
    "http://127.0.0.1:8080",
];

/// A Cloudflare Pages preview of the site: `https://<one label>.lifecompute-site.pages.dev`.
/// One label of letters, digits and hyphens, so nothing can sneak in with dots.
fn is_site_preview(origin: &str) -> bool {
    let Some(host) = origin.strip_prefix("https://") else { return false };
    if host == "lifecompute-site.pages.dev" {
        return true;
    }
    host.strip_suffix(".lifecompute-site.pages.dev")
        .is_some_and(|l| !l.is_empty() && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
}

fn site_may_send(origin: &str) -> bool {
    TX_SITES.contains(&origin) || is_site_preview(origin)
}

fn set(r: &mut Response, name: header::HeaderName, value: &str) {
    if let Ok(v) = HeaderValue::from_str(value) {
        r.headers_mut().insert(name, v);
    }
}

/// Answer a browser's preflight, the question it asks before a cross-origin
/// request that is not a plain read. Also answers Chrome's extra question when a
/// public site reaches for a private address (`Access-Control-Request-Private-Network`).
fn preflight(path: &str, origin: Option<&str>) -> Response {
    let mut r = StatusCode::NO_CONTENT.into_response();
    if path == "/v1/tx" {
        // Only the listed sites may even ask to send.
        if let Some(o) = origin.filter(|o| site_may_send(o)) {
            set(&mut r, header::ACCESS_CONTROL_ALLOW_ORIGIN, o);
            set(&mut r, header::ACCESS_CONTROL_ALLOW_METHODS, "POST, OPTIONS");
            set(&mut r, header::ACCESS_CONTROL_ALLOW_HEADERS, "content-type");
            set(&mut r, header::ACCESS_CONTROL_MAX_AGE, "600");
            set(&mut r, header::VARY, "origin");
            r.headers_mut().insert("access-control-allow-private-network", HeaderValue::from_static("true"));
        }
    } else {
        // Reads: any site, GET only. Anything else on any other path gets no
        // permission, so a preflight for a POST there fails in the browser.
        set(&mut r, header::ACCESS_CONTROL_ALLOW_ORIGIN, "*");
        set(&mut r, header::ACCESS_CONTROL_ALLOW_METHODS, "GET, OPTIONS");
        set(&mut r, header::ACCESS_CONTROL_MAX_AGE, "600");
        r.headers_mut().insert("access-control-allow-private-network", HeaderValue::from_static("true"));
    }
    r
}

// ---------------------------------------------------------------- reads

/// Everything a dashboard wants in one call, so a page load is one request.
async fn status(State(api): State<Api>) -> ApiResult {
    let peers = api.svc.peer_count();
    let best_peer = api.svc.best_peer_height();
    let v = api
        .svc
        .with_chain(move |c| {
            let (tip, height) = c.tip();
            let epoch = height / params::EPOCH_BLOCKS;
            let st = c.state();
            json!({
                "network": hex(&st.header_at(0).map(|h| h.id()).unwrap_or([0u8; 32])),
                "height": height,
                "tip": hex(&tip),
                "epoch": epoch,
                "difficulty": crate::chain::required_difficulty(&st, height + 1),
                "pool_quanta": st.pool(epoch),
                "book_pages": st.book_len(),
                "block_seconds": params::BLOCK_SECONDS,
                "epoch_blocks": params::EPOCH_BLOCKS,
                "quanta_per_matter": params::QUANTA_PER_MATTER,
            })
        })
        .await
        .ok_or_else(gone)?;
    let mut v = v;
    v["peers"] = json!(peers);
    v["best_peer_height"] = json!(best_peer);
    v["synced"] = json!(peers > 0 && best_peer <= v["height"].as_u64().unwrap_or(0));
    Ok(Json(v))
}

/// The open task and the target it serves.
async fn task(State(api): State<Api>) -> ApiResult {
    api.svc
        .with_chain(move |c| {
            let (_, height) = c.tip();
            let epoch = height / params::EPOCH_BLOCKS;
            let st = c.state();
            let Some(t) = st.task(epoch) else {
                return json!({ "open": false, "epoch": epoch });
            };
            let target = st.target(&t.target_id);
            json!({
                "open": true,
                "epoch": epoch,
                "task_id": hex(&t.id()),
                "dataset_hash": hex(&t.dataset_hash),
                "dataset_url": t.dataset_url,
                "reward_pool_quanta": t.reward_pool,
                "submissions_close_at": epoch * params::EPOCH_BLOCKS + params::SUBMIT_END,
                "target": target.map(|x| json!({
                    "id": hex(&t.target_id),
                    "name": x.name,
                    "class": format!("{:?}", x.class),
                    "external_ref": x.external_ref,
                })),
            })
        })
        .await
        .map(Json)
        .ok_or_else(gone)
}

#[derive(serde::Deserialize)]
struct Limit {
    limit: Option<usize>,
}

/// The book: what the chain has accepted as a finding.
async fn book(State(api): State<Api>, Query(q): Query<Limit>) -> ApiResult {
    let limit = q.limit.unwrap_or(50).min(500);
    api.svc
        .with_chain(move |c| {
            let st = c.state();
            let pages = st.recent_pages(limit);
            let items: Vec<Value> = pages
                .iter()
                .map(|p| {
                    json!({
                        "finding_id": hex(&p.finding_id),
                        "task_id": hex(&p.task_id),
                        "target_id": hex(&p.target_id),
                        "score": p.score,
                        "label": format!("{:?}", p.label),
                        "accepted_block": p.accepted_block,
                    })
                })
                .collect();
            json!({ "total": st.book_len(), "pages": items })
        })
        .await
        .map(Json)
        .ok_or_else(gone)
}

/// What the swarm currently thinks, as of its last pass.
async fn swarm(State(api): State<Api>) -> ApiResult {
    let best = api.best.lock().ok().and_then(|b| *b);
    let nanos = api.svc.with_chain(|c| c.released_nanos(1, 100_000).len()).await.ok_or_else(gone)?;
    Ok(Json(json!({
        "released_nanos": nanos,
        "best": best.map(|a| json!({
            "candidate": a.candidate,
            "score": a.score,
            "spread": a.spread,
            "voters": a.voters,
        })),
    })))
}

/// A wallet asking about itself.
/// What has moved through an account, oldest first.
///
/// A wallet that can only show a balance cannot answer the question people
/// actually ask of it — where did this come from, and did my payment arrive.
/// Every movement is recorded as the chain applies it, so this reports what
/// happened rather than reconstructing a guess from block bodies.
async fn history(State(api): State<Api>, Path(address): Path<String>) -> ApiResult {
    let addr = Address::parse(&address).map_err(|_| bad("not a matter1 address"))?;
    api.svc
        .with_chain(move |c| {
            let rows: Vec<_> = c
                .state()
                .history(&addr, 500)
                .into_iter()
                .map(|m| {
                    let other = if m.other.0 == [0u8; 32] { serde_json::Value::Null } else { m.other.to_string().into() };
                    json!({
                        "height": m.height,
                        "kind": crate::Reason::name(m.kind),
                        "amount_quanta": m.amount,
                        "amount_matter": format!("{}.{:08}", m.amount / params::QUANTA_PER_MATTER, m.amount % params::QUANTA_PER_MATTER),
                        "counterparty": other,
                    })
                })
                .collect();
            json!({ "address": address, "movements": rows })
        })
        .await
        .map(Json)
        .ok_or_else(gone)
}

async fn account(State(api): State<Api>, Path(address): Path<String>) -> ApiResult {
    let addr = Address::parse(&address).map_err(|_| bad("not a matter1 address"))?;
    api.svc
        .with_chain(move |c| {
            let acc = c.state().account(&addr);
            json!({
                "address": address,
                "balance_quanta": acc.balance,
                "balance_matter": acc.balance / params::QUANTA_PER_MATTER,
                "nonce": acc.nonce,
            })
        })
        .await
        .map(Json)
        .ok_or_else(gone)
}

// ---------------------------------------------------------------- miners

/// What a miner needs to start work. SWARMTR asks for this, trains until a
/// nano's weights beat the target, and posts the block back.
async fn work(State(api): State<Api>) -> ApiResult {
    api.svc
        .with_chain(move |c| {
            let w = c.mining_work();
            let (_, height) = c.tip();
            let epoch = height / params::EPOCH_BLOCKS;
            let dataset_url = c.state().task(epoch).map(|t| t.dataset_url.clone());
            json!({
                "prev": hex(&w.prev),
                "height": w.height,
                "task_id": hex(&w.task_id),
                "target": hex(&w.target),
                "data_hash": hex(&w.data_hash),
                "earliest_time": w.earliest_time,
                // Empty when the nano trains on the idle dataset, which every
                // node generates for itself and nobody has to download.
                "dataset_url": dataset_url,
                "arch_id": matter_train::ARCH_FP1024_H16,
                "hparam_id": matter_train::HP_CONSENSUS,
            })
        })
        .await
        .map(Json)
        .ok_or_else(gone)
}

#[derive(serde::Deserialize)]
struct HexBody {
    /// The canonically encoded object, hex. Not JSON: what the chain signs and
    /// hashes is the canonical bytes, so that is what crosses the wire.
    hex: String,
}

async fn submit_block(State(api): State<Api>, Json(body): Json<HexBody>) -> ApiResult {
    let raw = unhex(&body.hex).ok_or_else(|| bad("the block must be hex"))?;
    let block = Block::decode(&raw).map_err(|e| bad(format!("that is not a block: {e:?}")))?;
    let id = block.id();
    let height = block.header.height;
    let accepted = api.svc.with_chain(move |c| c.accept_block(block)).await.ok_or_else(gone)?;
    match accepted {
        Ok(()) => {
            api.svc.announce_block(id).await;
            Ok(Json(json!({ "accepted": true, "id": hex(&id), "height": height })))
        }
        Err(e) => Err(bad(format!("{e:?}"))),
    }
}

async fn submit_tx(State(api): State<Api>, Json(body): Json<HexBody>) -> ApiResult {
    let raw = unhex(&body.hex).ok_or_else(|| bad("the transaction must be hex"))?;
    let tx = Tx::decode(&raw).map_err(|e| bad(format!("that is not a transaction: {e:?}")))?;
    let id = tx.id();
    let accepted = api.svc.with_chain(move |c| c.accept_tx(tx)).await.ok_or_else(gone)?;
    match accepted {
        Ok(()) => {
            api.svc.announce_tx(id).await;
            Ok(Json(json!({ "accepted": true, "id": hex(&id) })))
        }
        Err(e) => Err(bad(format!("{e:?}"))),
    }
}

/// Tell browsers on other origins what they may do.
///
/// The website is served from somewhere else, so without this a browser refuses
/// to let its pages read a node at all, and the dashboard and the wallet pages
/// see a refused request that looks exactly like a node that is down.
///
/// - **Reads** (`GET`) are open to every site.
/// - **`POST /v1/tx`** is open to the sites in [`TX_SITES`], with a preflight.
/// - **Everything else that writes** gets no permission, so a browser cannot
///   make it, from any site. A program on this machine is not a browser and is
///   not affected.
pub fn with_cors(app: Router) -> Router {
    app.layer(axum::middleware::from_fn(|req: axum::extract::Request, next: axum::middleware::Next| async move {
        let origin = req.headers().get(header::ORIGIN).and_then(|v| v.to_str().ok()).map(str::to_owned);
        let path = req.uri().path().to_owned();
        let method = req.method().clone();
        if method == Method::OPTIONS {
            return preflight(&path, origin.as_deref());
        }
        let mut r = next.run(req).await;
        if method == Method::GET || method == Method::HEAD {
            set(&mut r, header::ACCESS_CONTROL_ALLOW_ORIGIN, "*");
        } else if method == Method::POST && path == "/v1/tx" {
            if let Some(o) = origin.as_deref().filter(|o| site_may_send(o)) {
                set(&mut r, header::ACCESS_CONTROL_ALLOW_ORIGIN, o);
                set(&mut r, header::VARY, "origin");
            }
        }
        r
    }))
}

/// Guard: a Hash32 is 32 bytes and hex of it is 64 characters, which several
/// responses above rely on.
const _: () = {
    assert!(std::mem::size_of::<Hash32>() == 32);
};


/// What a GPU miner sends back when it finds a nano whose weights beat the
/// target.
#[derive(serde::Deserialize)]
struct WorkFound {
    /// The nonce that won.
    nonce: u64,
    /// Where the reward goes. The miner chooses this, and it is bound into the
    /// nano's seed, so a block cannot be re-pointed at another address without
    /// redoing all of the work.
    miner: String,
    /// The parent the miner was working on, so stale work is refused rather
    /// than silently mined onto the wrong tip.
    prev: String,
}

/// Submit a winning nonce and let this node build the block around it.
///
/// `/v1/submit` takes a whole block, which an external miner cannot assemble:
/// it would need this node's mempool, its view of the open task and its swarm.
/// Mining hardware should not have to be a node as well, so it sends the one
/// thing only it has — the nonce — and the block is built here, against the
/// mempool this node already holds.
///
/// Trust comes from re-training. The nano's seed is fixed by the parent, the
/// miner's address, the nonce and the task, so there is exactly one nano this
/// submission can mean, and this node trains it to see whether its weights
/// really do beat the target. A forged submission costs the sender nothing and
/// gains them nothing.
async fn submit_work(State(api): State<Api>, Json(body): Json<WorkFound>) -> ApiResult {
    use matter_core::block::{meets_target, pot_seed};
    use matter_core::types::NanoSpec;
    use matter_train::ARCH_FP1024_H16;
    use matter_train::HP_CONSENSUS;

    let miner = Address::parse(&body.miner).map_err(|_| bad("that is not a MATTER address"))?;
    let prev: Hash32 = unhex(&body.prev)
        .and_then(|v| v.try_into().ok())
        .ok_or_else(|| bad("prev must be a 32-byte hex hash"))?;

    let work = api.svc.with_chain(|c| c.mining_work()).await.ok_or_else(gone)?;
    if work.prev != prev {
        return Err(bad(format!(
            "that work is stale: the chain has moved to {}. Fetch /v1/work again.",
            hex(&work.prev)
        )));
    }

    let data = {
        let mut ds = api.datasets.lock().expect("datasets");
        ds.get(&work.data_hash)
    }
    .ok_or_else(|| bad("this node does not hold the dataset for the open task"))?;

    let spec = NanoSpec {
        task_id: work.task_id,
        seed: pot_seed(&work.prev, &miner, body.nonce, &work.task_id),
        arch_id: ARCH_FP1024_H16,
        hparam_id: HP_CONSENSUS,
        data_hash: work.data_hash,
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };

    // One training, off the async executor: it is milliseconds of solid CPU and
    // must not stall every other request.
    let spec_for_train = spec;
    let weights_hash = tokio::task::spawn_blocking(move || {
        matter_train::train(&data, &spec_for_train, ARCH_FP1024_H16, HP_CONSENSUS).map(|w| w.hash())
    })
    .await
    .map_err(|_| bad("verification did not finish"))?
    .map_err(|e| bad(format!("that nano does not train: {e:?}")))?;

    if !meets_target(&weights_hash, &work.target) {
        return Err(bad("those weights do not meet the target"));
    }

    let txs = api
        .svc
        .with_chain(move |c| c.select_txs(work.height, work.height / params::EPOCH_BLOCKS))
        .await
        .unwrap_or_default();

    let header = matter_core::BlockHeader {
        version: 1,
        prev: work.prev,
        height: work.height,
        time_unix: crate::net::now().max(work.earliest_time),
        epoch: work.height / params::EPOCH_BLOCKS,
        task_id: work.task_id,
        miner,
        nonce: body.nonce,
        nano: spec,
        weights_hash,
        tx_root: matter_core::tx_root(&txs),
        swarm_root: matter_core::swarm_root(&[]),
        target: work.target,
    };
    let block = Block { header, txs, swarm: vec![] };
    let id = block.id();
    let height = block.header.height;

    let accepted = api
        .svc
        .with_chain(move |c| c.accept_own(&block, &weights_hash))
        .await
        .ok_or_else(gone)?;
    match accepted {
        Ok(()) => {
            api.svc.announce_block(id).await;
            Ok(Json(json!({ "accepted": true, "id": hex(&id), "height": height })))
        }
        Err(e) => Err(bad(format!("{e:?}"))),
    }
}
