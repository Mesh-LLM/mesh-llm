//! Local inventory reconciliation and model advertisement.

use super::Node;

impl Node {
    pub(crate) async fn refresh_local_inventory_snapshot(
        &self,
    ) -> anyhow::Result<crate::runtime_data::InventoryScanOutcome> {
        self.refresh_local_inventory_snapshot_with(|| {
            Ok(crate::models::scan_local_inventory_snapshot_with_progress(
                |_| {},
            ))
        })
        .await
    }

    pub(crate) async fn refresh_local_inventory_snapshot_with<F>(
        &self,
        load: F,
    ) -> anyhow::Result<crate::runtime_data::InventoryScanOutcome>
    where
        F: FnOnce() -> crate::runtime_data::InventoryScanResult + Send + 'static,
    {
        let node = self.clone();
        tokio::spawn(async move {
            let outcome = node
                .runtime_data_collector()
                .coalesce_local_inventory_scan_outcome(load)
                .await
                .map_err(|error| anyhow::anyhow!(error))?;
            let mut models = outcome
                .snapshot
                .model_names
                .iter()
                .cloned()
                .collect::<Vec<_>>();
            models.sort();
            node.set_available_models(models).await;
            Ok(outcome)
        })
        .await
        .map_err(|error| anyhow::anyhow!("inventory reconciliation task failed: {error}"))?
    }
}
