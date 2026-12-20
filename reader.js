// Reading a pump display from digit detections: a line-for-line port of
// production/pump_reading.py (group_rows, read_display), checked against it
// by test_reader.mjs. Works in the browser (window.PumpReader) and in Node.
//
// A detection is [x1, y1, x2, y2, digit, conf] in image pixels.
(function (root) {
  'use strict';

  // A box shorter than this share of its row's usual digit height, at the
  // row's right end, is printed text (the S of "SAR" read as 5).
  const SHORT_BOX = 0.7;

  const median = (xs) => {
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };

  class Row {
    constructor(dets) { this.dets = dets; }
    get text() { return this.dets.map((d) => String(d[4])).join(''); }
    // The number this row may show, by decimals: most pumps show two, many
    // show a third on the amount and price (50.000, 2.180).
    values() {
      const t = this.text;
      const out = [];
      for (const d of [2, 3]) {
        if (/^\d+$/.test(t) && t.length > d) out.push([parseInt(t, 10) / Math.pow(10, d), d]);
      }
      return out;
    }
    get yc() { return this.dets.reduce((s, d) => s + (d[1] + d[3]) / 2, 0) / this.dets.length; }
    get minConf() { return Math.min(...this.dets.map((d) => d[5])); }
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy;
    const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return union > 0 ? inter / union : 0;
  }

  // [seg] without printed text read as digits at its right end.
  function trimLabel(seg) {
    if (SHORT_BOX >= 1 || seg.length < 3) return seg;
    const tall = median(seg.map((d) => d[3] - d[1]));
    while (seg.length >= 3 && seg[seg.length - 1][3] - seg[seg.length - 1][1] < SHORT_BOX * tall) {
      seg = seg.slice(0, -1);
    }
    return seg;
  }

  // Digits into display rows, top to bottom, each left to right.
  function groupRows(dets) {
    const byConf = [...dets].sort((a, b) => b[5] - a[5]);
    const kept = [];
    for (const d of byConf) {
      if (kept.every((k) => iou(d, k) < 0.5)) kept.push(d);
    }
    if (!kept.length) return [];
    const medH = median(kept.map((d) => d[3] - d[1]));

    const rows = [];
    for (const d of [...kept].sort((a, b) => (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2)) {
      const yc = (d[1] + d[3]) / 2;
      let best = null;
      for (const row of rows) {
        const ryc = row.reduce((s, x) => s + (x[1] + x[3]) / 2, 0) / row.length;
        if (Math.abs(yc - ryc) < 0.6 * medH && (best === null || Math.abs(yc - ryc) < best[0])) {
          best = [Math.abs(yc - ryc), row];
        }
      }
      if (best) best[1].push(d);
      else rows.push([d]);
    }

    const out = [];
    for (const row of rows) {
      row.sort((a, b) => a[0] - b[0]);
      const medW = median(row.map((d) => d[2] - d[0]));
      let seg = [row[0]];
      for (let i = 1; i < row.length; i++) {
        const prev = row[i - 1], d = row[i];
        if (d[0] - prev[2] > 2.5 * medW) {
          out.push(new Row(trimLabel(seg)));
          seg = [];
        }
        seg.push(d);
      }
      out.push(new Row(trimLabel(seg)));
    }
    out.sort((a, b) => a.yc - b.yc);
    return out;
  }

  // amount = litres x price, as a pump rounds them (litres shown rounded or
  // cut to two decimals; amount from the true litres, rounded).
  function consistent(amount, liters, price) {
    return (liters - 0.005) * price - 0.006 <= amount && amount <= (liters + 0.01) * price + 0.006;
  }

  // consistent() with two hundredths of a litre either way: for spotting a
  // second pump screen whose digits the model read a little off.
  function nearlyConsistent(amount, liters, price) {
    return (liters - 0.025) * price - 0.006 <= amount && amount <= (liters + 0.03) * price + 0.006;
  }

  // Python's tuple comparison for the scores used below.
  function cmp(a, b) {
    for (let i = 0; i < a.length; i++) {
      const x = Number(a[i]), y = Number(b[i]);
      if (x !== y) return x > y ? 1 : -1;
    }
    return 0;
  }

  // The amount, litres and price if the rows agree (amount = litres x
  // price on a real price); null when they don't (the app asks the AI).
  // [prices]: the station's price, or a list of real prices; [minLiters]:
  // below it a reading isn't trusted (a dropped digit reads ten times
  // smaller); [rejectAmbiguous]: two readings on different rows (two pump
  // screens in one photo) give no answer.
  function readDisplay(rows, { prices = null, priceRange = [0.5, 30], minLiters = 0, rejectAmbiguous = false } = {}) {
    const P = prices && prices.length ? prices : null;
    const cands = [];
    rows.forEach((r, i) => r.values().forEach(([v, d]) => cands.push([i, v, d])));
    let best = null;
    for (const [ia, a, da] of cands) {
      for (const [il, l, dl] of cands) {
        if (il === ia || l <= 0 || a <= 0 || dl !== 2) continue;
        for (const [ip, p, dp] of cands) {
          if (ip === ia || ip === il) continue;
          if (P) {
            if (!P.some((k) => Math.abs(p - k) < 0.0051)) continue;
          } else if (!(priceRange[0] <= p && p <= priceRange[1])) continue;
          if (!consistent(a, l, p) || l < minLiters) continue;
          const score = [ia < il && il < ip, -(da + dl + dp), -(ia + il + ip)];
          if (best === null || cmp(score, best[0]) > 0) {
            best = [score, { amount: a, liters: l, price: p, rows: [ia, il, ip] }];
          }
        }
      }
    }
    if (best !== null && rejectAmbiguous) {
      const chosen = best[1];
      for (const [ia, a] of cands) {
        for (const [il, l, dl] of cands) {
          if (il === ia || dl !== 2 || a <= 0 || l < Math.max(minLiters, 0.01)) continue;
          if (chosen.rows.slice(0, 2).includes(ia) || chosen.rows.slice(0, 2).includes(il)) continue;
          if (Math.abs(a - chosen.amount) < 0.006 && Math.abs(l - chosen.liters) < 0.006) continue;
          if (nearlyConsistent(a, l, chosen.price)) return null;
        }
      }
    }
    if (best === null && P) {
      // Two rows are enough when the price is known (Wayne and Gilbarco
      // pumps show it on a separate small screen, or none). The amount must
      // be the upper row: swapped, a price row read as the amount can add up
      // with a dropped-digit litres row (21.80 = 10.00 x 2.18).
      const pairs = [];
      for (const [ia, a, da] of cands) {
        for (const [il, l, dl] of cands) {
          if (il === ia || dl !== 2 || a <= 0 || l < Math.max(minLiters, 0.01)) continue;
          if (ia > il) continue;
          const fits = P.filter((p) => consistent(a, l, p));
          if (fits.length) {
            let p = fits[0];
            for (const q of fits) if (Math.abs(a - l * q) < Math.abs(a - l * p)) p = q;
            pairs.push([[ia < il, -(da + dl), -(ia + il)], { amount: a, liters: l, price: p, rows: [ia, il, -1] }]);
          }
        }
      }
      if (pairs.length) {
        pairs.sort((x, y) => cmp(y[0], x[0]));
        const chosen = pairs[0][1];
        if (rejectAmbiguous) {
          for (const [, other] of pairs.slice(1)) {
            const disjoint = !other.rows.slice(0, 2).some((i) => chosen.rows.slice(0, 2).includes(i));
            const same = Math.abs(other.amount - chosen.amount) < 0.006 && Math.abs(other.liters - chosen.liters) < 0.006;
            if (disjoint && !same) return null;
          }
          // A second screen read a little off is still a second screen.
          for (const [ia, a] of cands) {
            for (const [il, l, dl] of cands) {
              if (il === ia || dl !== 2 || a <= 0 || l < Math.max(minLiters, 0.01) || ia > il) continue;
              if (chosen.rows.slice(0, 2).includes(ia) || chosen.rows.slice(0, 2).includes(il)) continue;
              if (Math.abs(a - chosen.amount) < 0.006 && Math.abs(l - chosen.liters) < 0.006) continue;
              if (nearlyConsistent(a, l, chosen.price)) return null;
            }
          }
        }
        best = pairs[0];
      }
    }
    return best ? best[1] : null;
  }

  const api = { Row, groupRows, readDisplay, consistent, SHORT_BOX };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PumpReader = api;
})(typeof window !== 'undefined' ? window : globalThis);
