const HOT_HELPER_RE =
  /\b(?:simde_mm_(perm_epi8_|vslo|vsro|sllv_epi16|srlv_epi16|srav_epi16|alignr_epi8)|(Vector(?:MaskL|MaskR|ShiftTableL|ShiftTableR)))\b/g;

export function hotKernelPredicate(ranges) {
  const parsed = (ranges || []).map(([start, end]) => {
    const lo = Number(start);
    const hi = Number(end);
    if (!Number.isInteger(lo) || !Number.isInteger(hi) || lo >= hi) {
      throw new Error(`Invalid hotVectorKernels range: ${start}..${end}`);
    }
    return [lo, hi];
  });
  return (name) => {
    const m = /^sub_([0-9A-F]{8})$/.exec(name);
    if (!m) return false;
    const va = parseInt(m[1], 16);
    return parsed.some(([lo, hi]) => va >= lo && va < hi);
  };
}

const ALLOWED_PPC_CTX_FIELDS = new Set([
  "lr",
  "ctr",
  "xer",
  "reserved",
  "msr",
  "fpscr",
  "vscr_sat",
  "last_indirect_target",
  "dispatch_address",
]);
for (let i = 0; i < 32; i++) {
  ALLOWED_PPC_CTX_FIELDS.add(`r${i}`);
  ALLOWED_PPC_CTX_FIELDS.add(`f${i}`);
}
for (let i = 0; i < 128; i++) {
  ALLOWED_PPC_CTX_FIELDS.add(`v${i}`);
}
for (let i = 0; i < 8; i++) {
  ALLOWED_PPC_CTX_FIELDS.add(`cr${i}`);
}

const FORBIDDEN_IDENT_RE =
  /^(?:REX_CALL_.*|REX_LOOKUP_FUNC|REX_MM_.*|MMIOHandler|REX_ORACLE_.*|setjmp|longjmp|_setjmp|_longjmp|sigsetjmp|siglongjmp|throw|catch|asm|__asm|__asm__|PPCContext|_eh_ctx_ext|_eh_ctx_guard|sub_[0-9A-Fa-f]{6,}|__imp__.*)$/;

const GUEST_STORE_IDENT_RE =
  /^(?:REX_STORE_U(?:8|16|32|64)|simde_mm_store_ps|simde_mm_store_si128|memset|memcpy)$/;

function isIdentStart(ch) {
  return (ch >= 65 && ch <= 90) || (ch >= 97 && ch <= 122) || ch === 95;
}

function isIdentChar(ch) {
  return isIdentStart(ch) || (ch >= 48 && ch <= 57);
}

function tokenizeBody(src, startIdx, endIdx) {
  const tokens = [];
  let i = startIdx;
  let atLineStart = true;
  while (i < endIdx) {
    const ch = src.charCodeAt(i);
    if (ch === 10) {
      atLineStart = true;
      i++;
      continue;
    }
    if (ch === 32 || ch === 9 || ch === 13 || ch === 12) {
      i++;
      continue;
    }
    if (ch === 47 && i + 1 < endIdx && src.charCodeAt(i + 1) === 47) {
      i += 2;
      while (i < endIdx && src.charCodeAt(i) !== 10) i++;
      continue;
    }
    if (ch === 47 && i + 1 < endIdx && src.charCodeAt(i + 1) === 42) {
      i += 2;
      while (i + 1 < endIdx && !(src.charCodeAt(i) === 42 && src.charCodeAt(i + 1) === 47)) {
        if (src.charCodeAt(i) === 10) atLineStart = true;
        i++;
      }
      i += 2;
      continue;
    }
    if (ch === 35 && atLineStart) {
      return null;
    }
    atLineStart = false;
    if (ch === 34 || ch === 39) {
      const quote = ch;
      i++;
      while (i < endIdx) {
        const c = src.charCodeAt(i);
        if (c === 92) {
          i += 2;
          continue;
        }
        i++;
        if (c === quote) break;
      }
      tokens.push({ kind: "lit", val: "" });
      continue;
    }
    if (ch >= 48 && ch <= 57) {
      const s = i;
      i++;
      while (i < endIdx && (isIdentChar(src.charCodeAt(i)) || src.charCodeAt(i) === 46 || src.charCodeAt(i) === 39)) i++;
      tokens.push({ kind: "num", val: src.slice(s, i) });
      continue;
    }
    if (isIdentStart(ch)) {
      const s = i;
      i++;
      while (i < endIdx && isIdentChar(src.charCodeAt(i))) i++;
      tokens.push({ kind: "id", val: src.slice(s, i) });
      continue;
    }
    if (ch === 45 && i + 1 < endIdx && src.charCodeAt(i + 1) === 62) {
      tokens.push({ kind: "op", val: "->" });
      i += 2;
      continue;
    }
    if (ch === 58 && i + 1 < endIdx && src.charCodeAt(i + 1) === 58) {
      tokens.push({ kind: "op", val: "::" });
      i += 2;
      continue;
    }
    if (ch === 38 && i + 1 < endIdx && src.charCodeAt(i + 1) === 38) {
      tokens.push({ kind: "op", val: "&&" });
      i += 2;
      continue;
    }
    tokens.push({ kind: "op", val: src[i] });
    i++;
  }
  return tokens;
}

function findMatchingBrace(src, openIdx) {
  let depth = 0;
  const len = src.length;
  let i = openIdx;
  while (i < len) {
    const ch = src.charCodeAt(i);
    if (ch === 47 && i + 1 < len && src.charCodeAt(i + 1) === 47) {
      i += 2;
      while (i < len && src.charCodeAt(i) !== 10) i++;
      continue;
    }
    if (ch === 47 && i + 1 < len && src.charCodeAt(i + 1) === 42) {
      i += 2;
      while (i + 1 < len && !(src.charCodeAt(i) === 42 && src.charCodeAt(i + 1) === 47)) i++;
      i += 2;
      continue;
    }
    if (ch === 34 || ch === 39) {
      const quote = ch;
      i++;
      while (i < len) {
        const c = src.charCodeAt(i);
        if (c === 92) {
          i += 2;
          continue;
        }
        i++;
        if (c === quote) break;
      }
      continue;
    }
    if (ch === 123) {
      depth++;
    } else if (ch === 125) {
      depth--;
      if (depth === 0) return i;
    }
    i++;
  }
  return -1;
}

function analyzeLeafCandidate(src, bodyStart, bodyEnd, opts) {
  const tokens = tokenizeBody(src, bodyStart, bodyEnd);
  if (!tokens || tokens.length === 0) return null;

  const touched = new Set();
  let storeCount = 0;
  let hasVectorField = false;

  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (tok.kind !== "id") continue;
    const v = tok.val;

    if (FORBIDDEN_IDENT_RE.test(v)) return null;
    if (GUEST_STORE_IDENT_RE.test(v)) storeCount++;

    if (v === "ctx") {
      const prev = t > 0 ? tokens[t - 1] : null;
      if (prev && (prev.val === "." || prev.val === "->" || prev.val === "::")) {
        return null;
      }
      if (prev && prev.kind === "op" && prev.val === "&") {
        const prevPrev = t > 1 ? tokens[t - 2] : null;
        const isBinaryOperand =
          prevPrev &&
          (prevPrev.kind === "num" ||
            (prevPrev.kind === "op" && (prevPrev.val === ")" || prevPrev.val === "]")) ||
            (prevPrev.kind === "id" &&
              prevPrev.val !== "return" &&
              prevPrev.val !== "case" &&
              prevPrev.val !== "sizeof" &&
              prevPrev.val !== "alignof" &&
              prevPrev.val !== "co_return" &&
              prevPrev.val !== "else" &&
              prevPrev.val !== "do"));
        if (!isBinaryOperand) return null;
      }
      const dot = t + 1 < tokens.length ? tokens[t + 1] : null;
      const fld = t + 2 < tokens.length ? tokens[t + 2] : null;
      if (!dot || dot.kind !== "op" || dot.val !== "." || !fld || fld.kind !== "id") {
        return null;
      }
      if (!ALLOWED_PPC_CTX_FIELDS.has(fld.val)) {
        return null;
      }
      const afterFld = t + 3 < tokens.length ? tokens[t + 3] : null;
      if (afterFld && afterFld.kind === "op" && afterFld.val === "(") {
        return null;
      }
      touched.add(fld.val);
      if (fld.val.charCodeAt(0) === 118 && fld.val !== "vscr_sat") {
        hasVectorField = true;
      }
    }
  }

  if (touched.size === 0) return null;
  const minVecStores = opts.minVecStores ?? 4;
  const minScalarStores = opts.minScalarStores ?? 16;
  const minScalarFields = opts.minScalarFields ?? 6;
  const qualifies =
    (hasVectorField && storeCount >= minVecStores) ||
    (!hasVectorField && storeCount >= minScalarStores && touched.size >= minScalarFields);
  if (!qualifies) return null;

  return [...touched].sort();
}

export function transformLeafCtxShadow(src, opts = {}) {
  const len = src.length;
  const edits = [];
  const hotBodies = [];
  let i = 0;
  let depth = 0;

  while (i < len) {
    const ch = src.charCodeAt(i);
    if (ch === 47 && i + 1 < len && src.charCodeAt(i + 1) === 47) {
      i += 2;
      while (i < len && src.charCodeAt(i) !== 10) i++;
      continue;
    }
    if (ch === 47 && i + 1 < len && src.charCodeAt(i + 1) === 42) {
      i += 2;
      while (i + 1 < len && !(src.charCodeAt(i) === 42 && src.charCodeAt(i + 1) === 47)) i++;
      i += 2;
      continue;
    }
    if (ch === 34 || ch === 39) {
      const quote = ch;
      i++;
      while (i < len) {
        const c = src.charCodeAt(i);
        if (c === 92) {
          i += 2;
          continue;
        }
        i++;
        if (c === quote) break;
      }
      continue;
    }
    if (ch === 123) {
      depth++;
      i++;
      continue;
    }
    if (ch === 125) {
      if (depth > 0) depth--;
      i++;
      continue;
    }
    if (depth === 0 && ch === 68  && src.startsWith("DEFINE_REX_FUNC(", i)) {
      const prevCh = i > 0 ? src.charCodeAt(i - 1) : 10;
      if (!isIdentChar(prevCh)) {
        const nameStart = i + "DEFINE_REX_FUNC(".length;
        const closeParen = src.indexOf(")", nameStart);
        if (closeParen > nameStart) {
          const fnName = src.slice(nameStart, closeParen).trim();
          if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(fnName)) {
            let openBrace = closeParen + 1;
            while (openBrace < len && (src[openBrace] === " " || src[openBrace] === "\t" || src[openBrace] === "\r" || src[openBrace] === "\n")) {
              openBrace++;
            }
            if (openBrace < len && src.charCodeAt(openBrace) === 123) {
              const closeBrace = findMatchingBrace(src, openBrace);
              if (closeBrace > openBrace) {
                const hot = !opts.isHot || opts.isHot(fnName);
                if (hot && opts.isHot) hotBodies.push({ start: openBrace + 1, end: closeBrace, fnName });
                const touched = hot ? analyzeLeafCandidate(src, openBrace + 1, closeBrace, opts) : null;
                if (touched) {
                  edits.push({
                    macroStart: i,
                    macroEnd: i + "DEFINE_REX_FUNC".length,
                    bodyInsertPos: openBrace + 1,
                    fnName,
                    touched,
                  });
                }
                i = closeBrace + 1;
                continue;
              }
            }
          }
        }
      }
    }
    i++;
  }

  const hotNames = hotBodies.map((b) => b.fnName);
  if (edits.length === 0 && hotBodies.length === 0) {
    return { code: src, shadowedCount: 0, shadowedNames: [], hotNames };
  }

  const out = [];
  let cursor = 0;
  const shadowedNames = [];
  const copyTo = (end) => {
    while (cursor < end) {
      const body = hotBodies.find((b) => b.end > cursor && b.start < end);
      const next = !body ? end : body.start > cursor ? body.start : Math.min(body.end, end);
      const text = src.slice(cursor, next);
      out.push(body && body.start <= cursor ? text.replace(HOT_HELPER_RE, "eh_fast_$1$2") : text);
      cursor = next;
    }
  };
  for (const e of edits) {
    shadowedNames.push(e.fnName);
    copyTo(e.macroStart);
    out.push("DEFINE_REX_LEAF_FUNC");
    out.push(src.slice(e.macroEnd, e.bodyInsertPos));
    const copyIn = e.touched.map((f) => `local.${f}=ext.${f};`).join(" ");
    const copyOut = e.touched.map((f) => `ext.${f}=local.${f};`).join(" ");
    out.push(
      `\n  struct _EhCtxGuard { PPCContext& __restrict ext; PPCContext local; ` +
        `__attribute__((always_inline)) explicit _EhCtxGuard(PPCContext& __restrict c) noexcept : ext(c) { ${copyIn} } ` +
        `__attribute__((always_inline)) ~_EhCtxGuard() noexcept { ${copyOut} } ` +
        `} _eh_ctx_guard(_eh_ctx_ext); PPCContext& ctx = _eh_ctx_guard.local;\n`
    );
    cursor = e.bodyInsertPos;
  }
  copyTo(len);
  return { code: out.join(""), shadowedCount: edits.length, shadowedNames, hotNames };
}
