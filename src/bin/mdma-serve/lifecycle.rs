use rama::error::BoxError;
use rama::graceful::Scope;
use std::future::Future;
use std::time::Duration;

#[cfg(unix)]
pub(super) fn shutdown_signal() -> std::io::Result<impl Future<Output = ()> + Send> {
    use tokio::signal::unix::{SignalKind, signal};
    // Register eagerly, before starting model loading.
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    Ok(async move {
        tokio::select! {
            _ = terminate.recv() => {}
            _ = interrupt.recv() => {}
        }
    })
}

#[cfg(not(unix))]
pub(super) fn shutdown_signal() -> std::io::Result<impl Future<Output = ()> + Send> {
    Ok(async {
        let _ = tokio::signal::ctrl_c().await;
    })
}

/// Runs `server` in `scope`. Once the scope is cancelled, work holding it has
/// `limit` to finish before the scope aborts what is left.
pub(super) async fn supervise(
    scope: Scope,
    server: impl Future<Output = Result<(), BoxError>>,
    limit: Duration,
) -> Result<(), BoxError> {
    let drain = scope.with_grace(limit).join_once_cancelled();
    tokio::pin!(drain);
    let result = tokio::select! {
        result = server => {
            result?;
            // The listener stopping does not mean connections or workers have finished.
            drain.await
        }
        result = &mut drain => result,
    };
    result
        .map_err(|e| format!("mdma shutdown deadline exceeded; terminating remaining work: {e}"))?;
    eprintln!("mdma shutdown complete");
    Ok(())
}

#[cfg(test)]
#[path = "lifecycle/tests.rs"]
mod tests;
