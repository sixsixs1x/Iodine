export interface SanitizeResult {
  text: string;
  strippedHooks: number;
  strippedUnknownSections: number;
}

export function sanitizeAnalysisToml(
  rawText: string,
  opts?: { keepIncludes?: string[] }
): SanitizeResult;
