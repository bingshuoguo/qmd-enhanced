/**
 * A potential break point in the document with a base score indicating quality.
 * Produced by regex scanning (chunker-legacy.ts) and tree-sitter (ast.ts).
 */
export interface BreakPoint {
  pos: number;    // character position
  score: number;  // base score (higher = better break point)
  type: string;   // for debugging: 'h1', 'h2', 'blank', etc.
}
