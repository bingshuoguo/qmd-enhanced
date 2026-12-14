/**
 * Leading YAML frontmatter block detection, shared by metadata extraction
 * (core/metadata.ts) and Markdown structure parsing (core/markdown.ts).
 */

export type FrontmatterBlock = {
  /** Raw YAML between the opening `---` line and the closing `---` / `...` line. */
  yaml: string;
  /** Offset in the original content where the body starts (after the closing line). */
  bodyStartOffset: number;
};

/**
 * Slice the YAML between a leading `---` line and a closing `---` or `...`
 * line. Tolerates a UTF-8 BOM and CRLF line endings. Returns null when the
 * document has no complete leading frontmatter block.
 */
export function readFrontmatterBlock(content: string): FrontmatterBlock | null {
  const bomOffset = content.charCodeAt(0) === 0xfeff ? 1 : 0;
  const body = bomOffset > 0 ? content.slice(bomOffset) : content;

  const openMatch = body.match(/^---[ \t]*\r?\n/);
  if (!openMatch) return null;

  const yamlStart = openMatch[0].length;
  const closeMatch = body.slice(yamlStart).match(/^(?:---|\.\.\.)[ \t]*(?:\r?\n|$)/m);
  if (!closeMatch || closeMatch.index === undefined) return null;

  return {
    yaml: body.slice(yamlStart, yamlStart + closeMatch.index),
    bodyStartOffset: bomOffset + yamlStart + closeMatch.index + closeMatch[0].length,
  };
}
