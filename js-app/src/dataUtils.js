
export function normalizeArray(arr, scaleType, params) {
  if (scaleType === 'raw') return arr;
  if (scaleType === 'zscore') {
    const { mean, std } = params;
    if (std === 0) return arr.map(() => 0);
    return arr.map(v => (v - mean) / std);
  }
  const { max } = params;
  if (max === 0) return arr.map(() => 0);
  return arr.map(v => v / max);
}

export function normalizeValue(v, scaleType, params) {
  if (scaleType === 'raw') return v;
  if (scaleType === 'zscore') {
    const { mean, std } = params;
    return std > 0 ? (v - mean) / std : 0;
  }
  return params.max > 0 ? v / params.max : 0;
}

// Max of the normalised distribution — used for axis/shape bounds
export function normMax(scaleType, params) {
  if (scaleType === 'norm') return 1.0;
  if (scaleType === 'raw') return params.max;
  return params.std > 0 ? (params.max - params.mean) / params.std : 0;
}

// Largest raw density of the given conditions across all clips. With 'raw' scaling the y-axis is fixed to this,
// so level differences between clips stay visible and adjacent clips meet at the same value.
const _rawMaxCache = new WeakMap();
export function globalRawMax(appData, conds) {
  let byKey = _rawMaxCache.get(appData);
  if (!byKey) { byKey = {}; _rawMaxCache.set(appData, byKey); }
  const key = conds.join('|');
  if (byKey[key] === undefined) {
    let m = 0;
    for (const cn of appData.clips) {
      for (const c of conds) {
        const arr = appData.data[cn].distributions[c] || [];
        for (const v of arr) if (v > m) m = v;
      }
    }
    byKey[key] = m;
  }
  return byKey[key];
}

export function frameUrl(clipName, peakIndex, numFrames, timeOffset, pdfLen, imageBase) {
  const rawS       = peakIndex / 1000.0 + timeOffset;
  const clipTotalS = pdfLen   / 1000.0 + timeOffset;
  let f = Math.floor((rawS / clipTotalS) * numFrames);
  f = Math.max(0, Math.min(f, numFrames - 1));
  return `${imageBase}${clipName}/frames${String(f).padStart(4, '0')}.jpg`;
}

export function fmtTs(tS) {
  const m = Math.floor(tS / 60);
  const s = tS % 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`;
}
