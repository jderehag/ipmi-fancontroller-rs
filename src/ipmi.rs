use std::io;
use std::os::unix::io::RawFd;
use std::sync::atomic::{AtomicU32, Ordering};

use libc::{c_int, c_long, c_short, c_ulong, c_void, ioctl, open, poll, pollfd, O_RDWR, POLLIN};

// ioctl request codes verified against kernel headers (see PLAN.md).
pub const IPMICTL_SEND_COMMAND: c_ulong = 0x8028_690d;
pub const IPMICTL_RECEIVE_MSG_TRUNC: c_ulong = 0xc030_690b;

// ipmi_system_interface_addr (8 bytes, matches <linux/ipmi.h>):
//   int addr_type  (4) + short channel (2) + unsigned char lun (1) + 1 implicit pad = 8
const IPMI_SYSTEM_INTERFACE_ADDR_TYPE: c_int = 0x0c;
const IPMI_BMC_CHANNEL: c_short = 0xf;

#[repr(C)]
struct IpmiSystemInterfaceAddr {
    addr_type: c_int,
    channel: c_short,
    lun: u8,
    _pad: u8,
}

// ipmi_msg (16 bytes)
#[repr(C)]
struct IpmiMsg {
    netfn: u8,
    cmd: u8,
    data_len: u16,
    data: *mut u8,
}

// ipmi_req (40 bytes)
#[repr(C)]
struct IpmiReq {
    addr: *mut c_void,
    addr_len: u32,
    msgid: c_long,
    msg: IpmiMsg,
}

// ipmi_recv (48 bytes)
#[repr(C)]
struct IpmiRecv {
    recv_type: c_int,
    addr: *mut c_void,
    addr_len: u32,
    msgid: c_long,
    msg: IpmiMsg,
}

static NEXT_MSGID: AtomicU32 = AtomicU32::new(1);

/// Abstraction over the IPMI request/response round-trip.
///
/// The single real implementor is [`IpmiDevice`], which talks to `/dev/ipmi0`
/// via ioctl. Higher-level code (SDR walk, sensor reads) depends only on this
/// trait so it can be unit-tested against a scripted fake without hardware.
pub trait Transport {
    /// Send an IPMI request and receive the response.
    ///
    /// Returns `(completion_code, response_data)`.
    fn send_recv(&mut self, netfn: u8, cmd: u8, data: &[u8]) -> Result<(u8, Vec<u8>), io::Error>;
}

/// A handle to the IPMI device file.
pub struct IpmiDevice {
    fd: RawFd,
}

impl IpmiDevice {
    /// Open the IPMI character device (typically `/dev/ipmi0`).
    pub fn open(path: &str) -> Result<Self, io::Error> {
        let path_cstr = std::ffi::CString::new(path)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        // SAFETY: path_cstr is a valid NUL-terminated string; O_RDWR is a valid flag.
        let fd = unsafe { open(path_cstr.as_ptr(), O_RDWR) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { fd })
    }
}

impl Transport for IpmiDevice {
    fn send_recv(&mut self, netfn: u8, cmd: u8, data: &[u8]) -> Result<(u8, Vec<u8>), io::Error> {
        let msgid = c_long::from(NEXT_MSGID.fetch_add(1, Ordering::Relaxed));

        // Build address.
        let mut addr = IpmiSystemInterfaceAddr {
            addr_type: IPMI_SYSTEM_INTERFACE_ADDR_TYPE,
            channel: IPMI_BMC_CHANNEL,
            lun: 0,
            _pad: 0,
        };

        // SAFETY: size_of returns at most usize::MAX; on any realistic platform
        // the struct is 8 bytes, well within u32 range.
        #[allow(clippy::cast_possible_truncation)] // struct is 8 bytes, always fits u32
        let addr_len = std::mem::size_of::<IpmiSystemInterfaceAddr>() as u32;

        // Build request — we need a mutable copy of data for the pointer.
        let mut send_buf = data.to_vec();
        // SAFETY: IPMI data payloads are bounded by the protocol (max 255 bytes);
        // casting len() to u16 is safe here.
        #[allow(clippy::cast_possible_truncation)] // IPMI payload ≤ 255 bytes
        let send_data_len = send_buf.len() as u16;
        let mut req = IpmiReq {
            addr: std::ptr::addr_of_mut!(addr).cast::<c_void>(),
            addr_len,
            msgid,
            msg: IpmiMsg {
                netfn,
                cmd,
                data_len: send_data_len,
                data: if send_buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    send_buf.as_mut_ptr()
                },
            },
        };

        // SAFETY: fd is a valid open file descriptor; req is correctly laid out for
        // the IPMICTL_SEND_COMMAND ioctl as verified against kernel headers.
        let rc = unsafe { ioctl(self.fd, IPMICTL_SEND_COMMAND, &raw mut req) };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }

        // Poll until data is ready (2 s timeout).
        let mut pfd = pollfd {
            fd: self.fd,
            events: POLLIN,
            revents: 0,
        };
        // SAFETY: pfd is a valid pollfd struct; fd is open.
        let ready = unsafe { poll(&raw mut pfd, 1, 2000) };
        if ready < 0 {
            return Err(io::Error::last_os_error());
        }
        if ready == 0 {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "IPMI poll timeout"));
        }

        // Receive response.
        // The IPMI spec allows up to 255 bytes of response payload (+ 1 completion
        // code byte) = 256 bytes total.  Some SDR records on this board exceed
        // 64 bytes; IPMICTL_RECEIVE_MSG_TRUNC returns EMSGSIZE when the record
        // is larger than the buffer we advertise here, so we must allocate enough
        // to hold the largest possible response.
        let mut recv_buf = vec![0u8; 256];
        let mut recv_addr = IpmiSystemInterfaceAddr {
            addr_type: 0,
            channel: 0,
            lun: 0,
            _pad: 0,
        };
        // SAFETY: recv_buf is 256 bytes, well within u16 range.
        #[allow(clippy::cast_possible_truncation)] // recv_buf is 256 bytes, always fits u16
        let recv_data_len = recv_buf.len() as u16;
        let mut recv = IpmiRecv {
            recv_type: 0,
            addr: std::ptr::addr_of_mut!(recv_addr).cast::<c_void>(),
            addr_len,
            msgid: 0,
            msg: IpmiMsg {
                netfn: 0,
                cmd: 0,
                data_len: recv_data_len,
                data: recv_buf.as_mut_ptr(),
            },
        };

        // SAFETY: fd is valid; recv is correctly laid out for IPMICTL_RECEIVE_MSG_TRUNC.
        let rc = unsafe { ioctl(self.fd, IPMICTL_RECEIVE_MSG_TRUNC, &raw mut recv) };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }

        // `data_len` is reported back by the kernel. Clamp to the real buffer
        // size defensively — a misbehaving driver/BMC reporting data_len > 256
        // must not drive an out-of-bounds slice and panic.
        let data_len = (recv.msg.data_len as usize).min(recv_buf.len());
        if data_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty IPMI response",
            ));
        }

        // First byte of response data is the completion code.
        let completion_code = recv_buf[0];
        let payload = recv_buf[1..data_len].to_vec();
        Ok((completion_code, payload))
    }
}

impl Drop for IpmiDevice {
    fn drop(&mut self) {
        // SAFETY: fd is a valid open file descriptor owned by this struct.
        unsafe { libc::close(self.fd) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ioctl_constants_match_kernel_headers() {
        assert_eq!(IPMICTL_SEND_COMMAND, 0x8028_690d);
        assert_eq!(IPMICTL_RECEIVE_MSG_TRUNC, 0xc030_690b);
    }

    #[test]
    fn struct_sizes_match_kernel_abi() {
        assert_eq!(std::mem::size_of::<IpmiSystemInterfaceAddr>(), 8);
        assert_eq!(std::mem::size_of::<IpmiMsg>(), 16);
        // ipmi_req: two pointers (8 each on x86_64) + u32 + pad + c_long + IpmiMsg
        // = 8 + 4 + 4(pad) + 8 + 16 = 40
        assert_eq!(std::mem::size_of::<IpmiReq>(), 40);
        // ipmi_recv: c_int + pad + ptr + u32 + pad + c_long + IpmiMsg
        // = 4 + 4(pad) + 8 + 4 + 4(pad) + 8 + 16 = 48
        assert_eq!(std::mem::size_of::<IpmiRecv>(), 48);
    }

    #[test]
    #[ignore = "requires /dev/ipmi0"]
    fn live_fan_mode_read() {
        let mut dev = IpmiDevice::open("/dev/ipmi0").expect("open /dev/ipmi0");
        let (cc, data) = dev.send_recv(0x30, 0x45, &[0x00]).expect("send_recv");
        assert_eq!(cc, 0x00);
        assert!(!data.is_empty());
        // Expect 0x00 (Standard), 0x01 (Full), 0x02 (Optimal), or 0x04 (HeavyIO).
        assert!(
            matches!(data[0], 0x00 | 0x01 | 0x02 | 0x04),
            "unexpected fan mode byte: 0x{:02x}",
            data[0]
        );
    }
}
