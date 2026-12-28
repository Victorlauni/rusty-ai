use std::net::{IpAddr, Ipv4Addr};

pub use crate::text::{escape_fence_markers, fence_untrusted, FencedContent};

/// Check whether an IPv4 address belongs to a blocked non-public range.
fn check_ipv4_blocked(ip: Ipv4Addr) -> Option<&'static str> {
    let o = ip.octets();
    if o[0] == 0 {
        return Some("unspecified/this-network (0.0.0.0/8)");
    }
    if o[0] == 10 {
        return Some("RFC1918 private (10.0.0.0/8)");
    }
    if o[0] == 100 && (64..=127).contains(&o[1]) {
        return Some("CGNAT / Tailscale shared space (100.64.0.0/10)");
    }
    if o[0] == 127 {
        return Some("loopback (127.0.0.0/8)");
    }
    if o[0] == 169 && o[1] == 254 {
        return Some("link-local / cloud metadata (169.254.0.0/16)");
    }
    if o[0] == 172 && (16..=31).contains(&o[1]) {
        return Some("RFC1918 private (172.16.0.0/12)");
    }
    if o[0] == 192 && o[1] == 0 && o[2] == 0 {
        return Some("IETF protocol assignments (192.0.0.0/24)");
    }
    if o[0] == 192 && o[1] == 0 && o[2] == 2 {
        return Some("TEST-NET-1 documentation (192.0.2.0/24)");
    }
    if o[0] == 192 && o[1] == 168 {
        return Some("RFC1918 private (192.168.0.0/16)");
    }
    if o[0] == 198 && (18..=19).contains(&o[1]) {
        return Some("benchmarking (198.18.0.0/15)");
    }
    if o[0] == 198 && o[1] == 51 && o[2] == 100 {
        return Some("TEST-NET-2 documentation (198.51.100.0/24)");
    }
    if o[0] == 203 && o[1] == 0 && o[2] == 113 {
        return Some("TEST-NET-3 documentation (203.0.113.0/24)");
    }
    if (224..=239).contains(&o[0]) {
        return Some("multicast (224.0.0.0/4)");
    }
    if o[0] >= 240 {
        return Some("reserved/broadcast (240.0.0.0/4)");
    }
    None
}

/// Returns a block reason if `ip` belongs to any loopback, private, link-local,
/// CGNAT/Tailscale, cloud-metadata, multicast, unspecified, ULA, reserved, or
/// IPv4-mapped/compatible/NAT64/6to4/Teredo equivalent range.
pub fn is_blocked_ip(ip: IpAddr) -> Option<&'static str> {
    match ip {
        IpAddr::V4(v4) => check_ipv4_blocked(v4),
        IpAddr::V6(v6) => {
            if v6.is_unspecified() {
                return Some("IPv6 unspecified (::)");
            }
            if v6.is_loopback() {
                return Some("IPv6 loopback (::1)");
            }
            let seg = v6.segments();
            // IPv4-mapped IPv6 (::ffff:0:0/96)
            if seg[0] == 0
                && seg[1] == 0
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0
                && seg[5] == 0xffff
            {
                let v4 = Ipv4Addr::from(((seg[6] as u32) << 16) | (seg[7] as u32));
                return check_ipv4_blocked(v4).or(Some("IPv4-mapped IPv6 address"));
            }
            // RFC 2765 IPv4-translated IPv6 (::ffff:0:0:0/96)
            if seg[0] == 0
                && seg[1] == 0
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0xffff
                && seg[5] == 0
            {
                let v4 = Ipv4Addr::from(((seg[6] as u32) << 16) | (seg[7] as u32));
                return check_ipv4_blocked(v4)
                    .or(Some("IPv4-translated IPv6 address (::ffff:0:0:0/96)"));
            }
            // Deprecated IPv4-compatible IPv6 (::/96)
            if seg[0] == 0
                && seg[1] == 0
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0
                && seg[5] == 0
            {
                let v4 = Ipv4Addr::from(((seg[6] as u32) << 16) | (seg[7] as u32));
                return check_ipv4_blocked(v4);
            }
            // NAT64 well-known prefix (64:ff9b::/96)
            if seg[0] == 0x0064
                && seg[1] == 0xff9b
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0
                && seg[5] == 0
            {
                let v4 = Ipv4Addr::from(((seg[6] as u32) << 16) | (seg[7] as u32));
                return check_ipv4_blocked(v4);
            }
            // RFC 8215 local-use NAT64 (64:ff9b:1::/48)
            if seg[0] == 0x0064 && seg[1] == 0xff9b && seg[2] == 0x0001 {
                return Some("IPv6 local-use NAT64 (64:ff9b:1::/48)");
            }
            // RFC 6666 discard-only (100::/64)
            if seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 {
                return Some("IPv6 discard-only (100::/64)");
            }
            // Teredo (2001:0000::/32)
            if seg[0] == 0x2001 && seg[1] == 0x0000 {
                return Some("IPv6 Teredo (2001::/32)");
            }
            // 6to4 (2002::/16)
            if seg[0] == 0x2002 {
                return Some("IPv6 6to4 (2002::/16)");
            }
            if (seg[0] & 0xfe00) == 0xfc00 {
                return Some("IPv6 unique local (fc00::/7)");
            }
            if (seg[0] & 0xffc0) == 0xfe80 {
                return Some("IPv6 link-local (fe80::/10)");
            }
            if (seg[0] & 0xffc0) == 0xfec0 {
                return Some("IPv6 site-local (fec0::/10)");
            }
            if (seg[0] & 0xff00) == 0xff00 {
                return Some("IPv6 multicast (ff00::/8)");
            }
            if seg[0] == 0x2001 && seg[1] == 0x0db8 {
                return Some("IPv6 documentation (2001:db8::/32)");
            }
            None
        }
    }
}

/// Validates that `ip` is a globally routable public IP address.
pub fn validate_public_ip(ip: IpAddr) -> Result<(), &'static str> {
    match is_blocked_ip(ip) {
        Some(reason) => Err(reason),
        None => Ok(()),
    }
}

/// Returns `true` if `host` (lowercased, trailing dot stripped) falls under a
/// reserved local/private/Tailscale suffix that must never be contacted via
/// public egress or sandbox allowlists.
pub fn is_blocked_host_suffix(host: &str) -> bool {
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    h == "localhost"
        || h.ends_with(".localhost")
        || h == "local"
        || h.ends_with(".local")
        || h == "internal"
        || h.ends_with(".internal")
        || h == "ts.net"
        || h.ends_with(".ts.net")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_private_tailscale_metadata_teredo_and_mapped_ips() {
        let blocked = [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.99.88.48",
            "0.0.0.0",
            "192.0.2.1",
            "198.51.100.1",
            "203.0.113.1",
            "224.0.0.1",
            "240.0.0.1",
            "::1",
            "::",
            "fc00::1",
            "fe80::1",
            "ff02::1",
            "2001::1",
            "2001:db8::1",
            "2002:7f00:1::",
            "64:ff9b::127.0.0.1",
            "64:ff9b:1::1",
            "::ffff:127.0.0.1",
            "::ffff:100.99.88.48",
            "::ffff:169.254.169.254",
            "::ffff:0:127.0.0.1",
            "::ffff:0:169.254.169.254",
            "::ffff:0:1.1.1.1",
        ];
        for raw in blocked {
            let ip: IpAddr = raw.parse().unwrap();
            assert!(validate_public_ip(ip).is_err(), "expected {raw} blocked");
        }

        let allowed = [
            "1.1.1.1",
            "8.8.8.8",
            "93.184.216.34",
            "2606:2800:220:1:248:1893:25c8:1946",
        ];
        for raw in allowed {
            let ip: IpAddr = raw.parse().unwrap();
            assert!(validate_public_ip(ip).is_ok(), "expected {raw} allowed");
        }
    }

    #[test]
    fn blocks_reserved_host_suffixes() {
        for h in [
            "localhost",
            "foo.localhost",
            "oracle-main.tailfedf90.ts.net",
            "ts.net",
            "printer.local",
            "metadata.google.internal",
        ] {
            assert!(is_blocked_host_suffix(h), "expected {h} blocked");
        }
        for h in ["example.com", "api.github.com", "docs.rs"] {
            assert!(!is_blocked_host_suffix(h), "expected {h} allowed");
        }
    }
}
