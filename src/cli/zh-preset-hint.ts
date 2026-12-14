/**
 * Suggest the Chinese language preset when an index on the default English
 * embedding model is mostly Chinese. Shared by `qmde update` and `qmde doctor`.
 */

import { type Database } from "../storage/db.js";
import { type CollectionConfig } from "../config/collections.js";
import { normalizeEmbedModelAlias, DEFAULT_EMBED_MODEL } from "../core/model-presets.js";
import { containsHan } from "../core/text.js";
import { sampleActiveDocumentText } from "../storage/queries.js";

/**
 * Sample active documents in `db` to check if >= 30% contain Chinese text
 * while the user has not explicitly configured `lang` and is still on the
 * lightweight English default embedding model.
 */
export function shouldSuggestChinesePreset(
  db: Database,
  config: CollectionConfig | undefined,
  activeEmbedModel: string,
): boolean {
  if (config?.lang !== undefined) return false;
  if (normalizeEmbedModelAlias(activeEmbedModel) !== DEFAULT_EMBED_MODEL) return false;

  try {
    const rows = sampleActiveDocumentText(db);
    if (rows.length === 0) return false;
    let zhDocs = 0;
    for (const row of rows) {
      if (containsHan(row.title) || containsHan(row.sample)) {
        zhDocs++;
      }
    }
    return (zhDocs / rows.length) >= 0.3;
  } catch {
    return false;
  }
}

export function formatChinesePresetHint(): string {
  return `Detected Chinese documents while using the lightweight default embedding model (gemma-300m). ` +
    `Run 'qmde config set lang zh' (or 'multi' for bilingual repos) to switch to Qwen3-Embedding-0.6B.`;
}
