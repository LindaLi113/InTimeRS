# Data attribution and transformation notes

This archive distributes compact derived coverage maps, not raw feature
matrices. Each bundle preserves only split-local row coverage for the frozen
500-rule pool, positive-row indices, and provenance hashes. Users must retain
the source attribution and applicable terms when redistributing derivatives.

| Dataset | Frozen source identity | Frozen license metadata |
|---|---|---|
| Fraud | `kaggle:mlg-ulb-creditcardfraud` | Database Contents License (DbCL) v1.0; database identified as Open Database in the frozen Kaggle record |
| Bank | `openml:1461`; UCI DOI `10.24432/C5K306` | Public (OpenML metadata) |
| Australian | `uci:143`; DOI `10.24432/C59012` | CC BY 4.0 |
| South German | `uci:573`; DOI `10.24432/C5QG88` | CC BY 4.0 |
| MAGIC | `openml:1120`; UCI DOI `10.24432/C52C8B` | Public (OpenML metadata) |
| QSAR | `uci:254`; DOI `10.24432/C5H60M` | CC BY 4.0 |

The Fraud derivative is accompanied by its frozen DbCL designation and a clear
change notice: the raw database was split under the paper protocol, evaluated
against a train-fitted rule pool, and converted to ordered Roaring coverage
bitmaps. No transaction feature value, timestamp, cardholder field, or raw row
is included.

The authors provide this artifact for anonymous scientific evaluation. This
notice records the frozen workspace metadata and is not legal advice; submitters
should retain the original dataset notices required by the source terms.
