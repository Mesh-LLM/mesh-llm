//! How a config entry stores an operator's exchange grant. A table without any
//! setting means "no access"; one that only spells out defaults is incomplete.
use crate::OpenAiExchangeGrant;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

pub(crate) fn serialize<S: Serializer>(
    grant: &Option<OpenAiExchangeGrant>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match grant {
        Some(grant) if grant.is_empty() => serializer.serialize_some(&toml::Table::new()),
        grant => grant.serialize(serializer),
    }
}

pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<OpenAiExchangeGrant>, D::Error> {
    let Some(table) = Option::<toml::Table>::deserialize(deserializer)? else {
        return Ok(None);
    };
    let has_settings = !table.is_empty();
    let grant: OpenAiExchangeGrant = table.try_into().map_err(D::Error::custom)?;
    if has_settings && grant.is_empty() {
        return Err(D::Error::custom(
            "openai_exchange_grant: lifecycle grants require endpoints and phases; \
             leave the table empty to remove all access",
        ));
    }
    Ok(Some(grant))
}
