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
use axum::http::{header, HeaderValue, StatusCode};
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

pub fn router(svc: Svc, best: Arc<Mutex<Option<Assessment>>>) -> Router {
    Router::new()
        .route("/v1/status", get(status))
        .route("/v1/task", get(task))
        .route("/v1/book", get(book))
        .route("/v1/swarm", get(swarm))
        .route("/v1/account/{address}", get(account))
        .route("/v1/tx", post(submit_tx))
        .route("/v1/work", get(work))
        .route("/v1/submit", post(submit_block))
        .with_state(Api { svc, best })
}

/// Serve until the process ends.
pub async fn serve(addr: SocketAddr, svc: Svc, best: Arc<Mutex<Option<Assessment>>>) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, router(svc, best)).await
}

/// The website is served from somewhere else, so browsers need to be told this
/// is allowed. Reads only: anything that writes is a localhost affair.
fn allow_reading_from_a_browser(mut r: Response) -> Response {
    r.headers_mut().insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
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
                "hparam_id": matter_train::HP_DEFAULT,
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

/// Wrap every response so a browser on another origin can read it.
pub fn with_cors(app: Router) -> Router {
    app.layer(axum::middleware::from_fn(|req: axum::extract::Request, next: axum::middleware::Next| async move {
        allow_reading_from_a_browser(next.run(req).await)
    }))
}

/// Guard: a Hash32 is 32 bytes and hex of it is 64 characters, which several
/// responses above rely on.
const _: () = {
    assert!(std::mem::size_of::<Hash32>() == 32);
};
