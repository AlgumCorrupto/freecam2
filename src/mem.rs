//! The ONLY file that touches the `pine-client` crate.
//! I couldn't read pine-client's src/ while writing this, so the method names below
//! (`read_u32`, `write_u32`, `read_u64`, `write_u64`) are the ones its README implies.
//! If one differs, fix it here and nothing else changes.

use std::error::Error;

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[allow(async_fn_in_trait)]
pub trait Memory {
    async fn read_u32(&self, addr: u32) -> Result<u32>;
    async fn write_u32(&self, addr: u32, v: u32) -> Result<()>;
    async fn read_u64(&self, addr: u32) -> Result<u64>;
    async fn write_u64(&self, addr: u32, v: u64) -> Result<()>;

    async fn read_f32(&self, addr: u32) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32(addr).await?))
    }
}

pub struct Pine(pine_client::PineClient);

impl Pine {
    /// Uses pine-client's platform default (TCP 28011 on Windows, unix socket elsewhere).
    pub fn connect() -> Result<Self> {
        pine_client::PineClient::new()
            .map(Pine)
            .map_err(|e| format!("PINE: {e:?}").into())
    }
}

fn err<E: std::fmt::Debug>(e: E) -> Box<dyn Error + Send + Sync> {
    format!("PINE: {e:?}").into()
}

impl Memory for Pine {
    async fn read_u32(&self, addr: u32) -> Result<u32> {
        self.0.read_u32(pine_client::MemoryAddress::new(addr)).await.map_err(err)
    }
    async fn write_u32(&self, addr: u32, v: u32) -> Result<()> {
        self.0.write_u32(pine_client::MemoryAddress::new(addr), v).await.map_err(err)
    }
    async fn read_u64(&self, addr: u32) -> Result<u64> {
        self.0.read_u64(pine_client::MemoryAddress::new(addr)).await.map_err(err)
    }
    async fn write_u64(&self, addr: u32, v: u64) -> Result<()> {
        self.0.write_u64(pine_client::MemoryAddress::new(addr), v).await.map_err(err)
    }
}

#[cfg(test)]
pub mod test_support {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    pub fn block_on<F: Future>(f: F) -> F::Output {
        fn noop(_: *const ()) {}
        fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VT)
        }
        static VT: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let w = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VT)) };
        let mut cx = Context::from_waker(&w);
        let mut f = pin!(f);
        loop {
            if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
                return v;
            }
        }
    }

    #[derive(Default)]
    pub struct Ram(pub RefCell<HashMap<u32, u32>>);
    impl Ram {
        pub fn set(&self, a: u32, v: u32) {
            self.0.borrow_mut().insert(a, v);
        }
    }
    impl Memory for &Ram {
        async fn read_u32(&self, a: u32) -> Result<u32> {
            Ok(*self.0.borrow().get(&a).unwrap_or(&0))
        }
        async fn write_u32(&self, a: u32, v: u32) -> Result<()> {
            self.set(a, v);
            Ok(())
        }
        async fn read_u64(&self, a: u32) -> Result<u64> {
            Ok(self.read_u32(a).await? as u64 | (self.read_u32(a + 4).await? as u64) << 32)
        }
        async fn write_u64(&self, a: u32, v: u64) -> Result<()> {
            self.write_u32(a, v as u32).await?;
            self.write_u32(a + 4, (v >> 32) as u32).await
        }
    }
}
