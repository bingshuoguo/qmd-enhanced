export type IndexErrorCode = 'INVALID_DOCUMENTS' | 'COLLECTION_CONFLICT' | 'INDEX_MISSING'
  | 'INDEX_INCOMPATIBLE' | 'READ_ONLY_UNAVAILABLE' | 'READ_ONLY' | 'INDEX_CHANGED'
  | 'NO_VECTORS' | 'EMBEDDING_FAILED';

export class IndexError extends Error {
  constructor(readonly code: IndexErrorCode, message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'IndexError';
  }
}
