//! Finding the network with nobody's help.
//!
//! A beacon on the local network, sent and listened for on a fixed UDP port.
//! Two machines on the same LAN find each other in seconds with no configuration
//! and no server. Off the LAN, the other three routes carry it: an address given
//! by hand, the peers remembered from last run, and peer exchange once any one
//! peer is reached.

use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::time::Duration;

use matter_core::hash::Hash32;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;

/// The beacon port. Fixed so peers need no prior knowledge of each other.
pub const BEACON_PORT: u16 = 49737;
pub const BEACON_EVERY: Duration = Duration::from_secs(20);
const MAGIC: &[u8; 4] = b"MTTR";
/// magic(4) + genesis(32) + nonce(8) + port(2)
const BEACON_LEN: usize = 46;

fn beacon(genesis: &Hash32, nonce: u64, port: u16) -> Vec<u8> {
    let mut v = Vec::with_capacity(BEACON_LEN);
    v.extend_from_slice(MAGIC);
    v.extend_from_slice(genesis);
    v.extend_from_slice(&nonce.to_be_bytes());
    v.extend_from_slice(&port.to_be_bytes());
    v
}

fn parse(buf: &[u8]) -> Option<(Hash32, u64, u16)> {
    if buf.len() != BEACON_LEN || &buf[0..4] != MAGIC {
        return None;
    }
    let genesis: Hash32 = buf[4..36].try_into().ok()?;
    let nonce = u64::from_be_bytes(buf[36..44].try_into().ok()?);
    let port = u16::from_be_bytes(buf[44..46].try_into().ok()?);
    Some((genesis, nonce, port))
}

/// Announce this node on the local network and report the peers that answer.
///
/// A beacon carries the genesis id, so a node on another chain is ignored
/// before a connection is ever opened, and our own nonce, so a node ignores the
/// echo of its own beacon.
pub async fn run(genesis: Hash32, nonce: u64, listen_port: u16, found: mpsc::Sender<SocketAddr>) {
    let sock = match UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, BEACON_PORT)).await {
        Ok(s) => s,
        // Another process holds the port — usually a second node on this
        // machine. Not fatal: the other discovery routes still work.
        Err(_) => return,
    };
    if sock.set_broadcast(true).is_err() {
        return;
    }
    let out = beacon(&genesis, nonce, listen_port);
    let bcast = SocketAddrV4::new(Ipv4Addr::BROADCAST, BEACON_PORT);
    let mut tick = tokio::time::interval(BEACON_EVERY);
    let mut buf = [0u8; 128];

    loop {
        tokio::select! {
            _ = tick.tick() => {
                let _ = sock.send_to(&out, bcast).await;
            }
            r = sock.recv_from(&mut buf) => {
                let Ok((n, from)) = r else { continue };
                let Some((g, their_nonce, port)) = parse(&buf[..n]) else { continue };
                // Our own echo, or a node on a different chain.
                if their_nonce == nonce || g != genesis || port == 0 {
                    continue;
                }
                let peer = SocketAddr::new(from.ip(), port);
                if found.send(peer).await.is_err() {
                    return;
                }
            }
        }
    }
}

/// Send one beacon immediately, so a node that has just started does not wait
/// a full interval to be noticed.
pub async fn announce_once(genesis: Hash32, nonce: u64, listen_port: u16) {
    let Ok(sock) = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)).await else { return };
    if sock.set_broadcast(true).is_err() {
        return;
    }
    let _ =
        sock.send_to(&beacon(&genesis, nonce, listen_port), SocketAddrV4::new(Ipv4Addr::BROADCAST, BEACON_PORT)).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_beacon_round_trips_and_rejects_junk() {
        let g = [9u8; 32];
        let b = beacon(&g, 7, 30303);
        assert_eq!(parse(&b), Some((g, 7, 30303)));
        assert_eq!(parse(b"MTTR"), None, "too short");
        let mut bad = b.clone();
        bad[0] = b'X';
        assert_eq!(parse(&bad), None, "wrong magic");
    }
}
