use futures_util::{FutureExt, StreamExt, stream};
use std::future::Future;
use std::time::Duration;

pub(super) const MAX_TARGETS: usize = 256;
const CONCURRENCY: usize = 8;

pub(super) async fn run<Item, Output, F, Fut, G>(
    items: Vec<Item>,
    timeout: Duration,
    f: F,
    on_timeout: G,
) -> Vec<Output>
where
    Item: Clone,
    F: Fn(Item) -> Fut,
    Fut: Future<Output = Output>,
    G: Fn(Item) -> Output,
{
    let total = items.len();
    let deadline = tokio::time::Instant::now() + timeout;
    let items_copy = items.clone();

    let mut ops = stream::iter(items_copy.into_iter().enumerate())
        .map(|(i, item)| f(item).map(move |r| (i, r)))
        .buffer_unordered(CONCURRENCY);

    let mut results: Vec<(usize, Output)> = Vec::with_capacity(total);
    loop {
        match tokio::time::timeout_at(deadline, ops.next()).await {
            Ok(Some(r)) => results.push(r),
            Ok(None) | Err(_) => break,
        }
    }
    drop(ops);

    if results.len() < total {
        let completed: std::collections::HashSet<usize> =
            results.iter().map(|(i, _)| *i).collect();
        results.extend(
            items
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !completed.contains(i))
                .map(|(i, item)| (i, on_timeout(item))),
        );
    }

    results.sort_by_key(|(i, _)| *i);
    results.into_iter().map(|(_, v)| v).collect()
}
