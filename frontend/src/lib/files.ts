export const MAX_MB = 50;
const ACCEPT = ["application/pdf", "image/png", "image/jpeg", "image/tiff"];

export function validateFile(f: File): string | null {
  if (!ACCEPT.includes(f.type) && !/\.(pdf|png|jpe?g|tiff?)$/i.test(f.name))
    return "Unsupported type. Use PDF, PNG, JPEG or TIFF.";
  if (f.size > MAX_MB * 1024 * 1024) return `Larger than ${MAX_MB} MB.`;
  if (f.size === 0) return "File is empty.";
  return null;
}
