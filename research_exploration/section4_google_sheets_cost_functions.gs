/**
 * Google Sheets custom functions for TAU Section 4 base protocol costs.
 *
 * Units:
 * - All costs are logical bits per party.
 * - "storage" means preprocessing material consumed during the online phase,
 *   plus transient generic triples consumed while generating subset-products
 *   tables.
 * - "offline comm" means communication to generate the preprocessed selection
 *   material from subset products.
 * - Local arithmetic work is not counted.
 */

function _NUM(x) {
  const v = Number(x);
  return Number.isFinite(v) ? v : 0;
}

function _INT(x) {
  return Math.floor(_NUM(x));
}

function _POS(x) {
  return Math.max(0, _INT(x));
}

function _BOOL(x) {
  return x === true || x === 1 || x === "1" || String(x).toLowerCase() === "true";
}

function _POW2(q) {
  q = _POS(q);
  return Math.pow(2, q);
}

function _ACTIVE() {
  for (let i = 0; i < arguments.length; i++) {
    if (_NUM(arguments[i]) <= 0) return false;
  }
  return true;
}

/**
 * DIGIT_COUNT(bits, digit_bits)
 *
 * @customfunction
 */
function DIGIT_COUNT(bits, digit_bits) {
  bits = _POS(bits);
  digit_bits = _POS(digit_bits);
  if (bits <= 0 || digit_bits <= 0) return 0;
  return Math.ceil(bits / digit_bits);
}

/**
 * DIGIT_LAST(bits, digit_bits)
 *
 * Width of the last digit in a base-2^digit_bits decomposition.
 *
 * @customfunction
 */
function DIGIT_LAST(bits, digit_bits) {
  bits = _POS(bits);
  digit_bits = _POS(digit_bits);
  const d = DIGIT_COUNT(bits, digit_bits);
  if (d <= 0) return 0;
  return bits - (d - 1) * digit_bits;
}

/**
 * HELPER_BITS(bits, digit_bits)
 *
 * Helper ring width c = ceil(bits / digit_bits) + 1.
 *
 * @customfunction
 */
function HELPER_BITS(bits, digit_bits) {
  const d = DIGIT_COUNT(bits, digit_bits);
  return d <= 0 ? 0 : d + 1;
}

/**
 * DIGIT_DOMAIN_SUM(bits, digit_bits)
 *
 * Sum_i 2^width_i over the digit widths of a bit decomposition.
 *
 * @customfunction
 */
function DIGIT_DOMAIN_SUM(bits, digit_bits) {
  bits = _POS(bits);
  digit_bits = _POS(digit_bits);
  const d = DIGIT_COUNT(bits, digit_bits);
  if (d <= 0) return 0;
  return (d - 1) * _POW2(digit_bits) + _POW2(DIGIT_LAST(bits, digit_bits));
}

/** @customfunction */
function DigitCount(bits, digit_bits) {
  return DIGIT_COUNT(bits, digit_bits);
}

/** @customfunction */
function DigitLast(bits, digit_bits) {
  return DIGIT_LAST(bits, digit_bits);
}

/** @customfunction */
function HelperBits(bits, digit_bits) {
  return HELPER_BITS(bits, digit_bits);
}

/** @customfunction */
function DigitSum(bits, digit_bits) {
  return DIGIT_DOMAIN_SUM(bits, digit_bits);
}

/**
 * DIGIT_SUBSET_OPEN_SUM(bits, digit_bits)
 *
 * Sum_i SUBSET_PRODS_OPEN(width_i) over the digit widths.
 *
 * @customfunction
 */
function DIGIT_SUBSET_OPEN_SUM(bits, digit_bits) {
  bits = _POS(bits);
  digit_bits = _POS(digit_bits);
  const d = DIGIT_COUNT(bits, digit_bits);
  if (d <= 0) return 0;
  return (d - 1) * SUBSET_PRODS_OPEN(digit_bits) + SUBSET_PRODS_OPEN(DIGIT_LAST(bits, digit_bits));
}

/** @customfunction */
function DIGIT_SUBSET_MULT_SUM(bits, digit_bits) {
  bits = _POS(bits);
  digit_bits = _POS(digit_bits);
  const d = DIGIT_COUNT(bits, digit_bits);
  if (d <= 0) return 0;
  return (d - 1) * SUBSET_PRODS_MULTS(digit_bits) + SUBSET_PRODS_MULTS(DIGIT_LAST(bits, digit_bits));
}

/** @customfunction */
function DIGIT_SUBSET_TRIPLE_TERM_SUM(bits, digit_bits) {
  bits = _POS(bits);
  digit_bits = _POS(digit_bits);
  const d = DIGIT_COUNT(bits, digit_bits);
  if (d <= 0) return 0;
  return (d - 1) * SUBSET_PRODS_TRIPLE_TERMS(digit_bits) + SUBSET_PRODS_TRIPLE_TERMS(DIGIT_LAST(bits, digit_bits));
}

/**
 * SUBSET_PRODS_OPEN(q)
 *
 * Opening count for PrepSubsetProds(q) using outer-product Beaver merges.
 *
 * @customfunction
 */
function SUBSET_PRODS_OPEN(q) {
  q = _POS(q);
  if (q <= 1) return 0;

  const qL = Math.ceil(q / 2);
  const qR = q - qL;

  return (
    SUBSET_PRODS_OPEN(qL) +
    SUBSET_PRODS_OPEN(qR) +
    (_POW2(qL) - 1) +
    (_POW2(qR) - 1)
  );
}

/**
 * SUBSET_PRODS_MULTS(q)
 *
 * Secure multiplications for PrepSubsetProds(q).
 *
 * @customfunction
 */
function SUBSET_PRODS_MULTS(q) {
  q = _POS(q);
  if (q <= 1) return 0;
  return _POW2(q) - q - 1;
}

/**
 * SUBSET_PRODS_TRIPLE_TERMS(q)
 *
 * Stored a/b/c entries in the recursive outer-product multiplication tree.
 *
 * @customfunction
 */
function SUBSET_PRODS_TRIPLE_TERMS(q) {
  q = _POS(q);
  if (q <= 1) return 0;
  const qL = Math.ceil(q / 2);
  const qR = q - qL;
  const leftTerms = _POW2(qL) - 1;
  const rightTerms = _POW2(qR) - 1;
  return (
    SUBSET_PRODS_TRIPLE_TERMS(qL) +
    SUBSET_PRODS_TRIPLE_TERMS(qR) +
    leftTerms +
    rightTerms +
    leftTerms * rightTerms
  );
}

/**
 * SUBSET_PRODS_ROUNDS(q)
 *
 * Multiplication rounds for PrepSubsetProds(q).
 *
 * @customfunction
 */
function SUBSET_PRODS_ROUNDS(q) {
  q = _POS(q);
  if (q <= 1) return 0;
  return Math.ceil(Math.log2(q));
}

/** @customfunction */
function SubsetProdsOpenCount(q) {
  return SUBSET_PRODS_OPEN(q);
}

/** @customfunction */
function PrepSubsetProdsMults(q) {
  return SUBSET_PRODS_MULTS(q);
}

/** @customfunction */
function PrepSubsetProdsTripleTerms(q) {
  return SUBSET_PRODS_TRIPLE_TERMS(q);
}

/** @customfunction */
function PrepSubsetProdsRounds(q) {
  return SUBSET_PRODS_ROUNDS(q);
}

/** @customfunction */
function PrepProdsToPointAdds(q) {
  q = _POS(q);
  return q <= 0 ? 0 : q * _POW2(q - 1);
}

/**
 * OPEN_COST(M, q, table_bits) = M * table_bits * SUBSET_PRODS_OPEN(q)
 *
 * @customfunction
 */
function OPEN_COST(M, q, table_bits) {
  return _NUM(M) * _NUM(table_bits) * SUBSET_PRODS_OPEN(q);
}

/**
 * SUBSET_PRODS_STORAGE(M, q, table_bits)
 *
 * Stores all nonempty Product(S) values.
 *
 * @customfunction
 */
function SUBSET_PRODS_STORAGE(M, q, table_bits) {
  M = _NUM(M);
  q = _POS(q);
  table_bits = _NUM(table_bits);
  if (q <= 0) return 0;
  return M * (_POW2(q) - 1) * table_bits;
}

/**
 * SUBSET_PRODS_STORAGE_WITH_MASK(M, q, table_bits)
 *
 * @customfunction
 */
function SUBSET_PRODS_STORAGE_WITH_MASK(M, q, table_bits) {
  return SUBSET_PRODS_STORAGE(M, q, table_bits) + _NUM(M) * _POS(q);
}

/**
 * SUBSET_PRODS_SCRATCH_STORAGE(M, q, mask_bits, output_bits)
 *
 * Transient material used to generate a subset-product table: the random leaf
 * bits and the generic triples for recursive subset-product multiplication.
 *
 * @customfunction
 */
function SUBSET_PRODS_SCRATCH_STORAGE(M, q, mask_bits, output_bits) {
  M = _NUM(M);
  q = _POS(q);
  mask_bits = _NUM(mask_bits);
  output_bits = _NUM(output_bits);
  if (M <= 0 || q <= 0 || output_bits <= 0) return 0;
  const leaf = M * q * (output_bits + (mask_bits === output_bits ? 0 : mask_bits));
  const triples = M * output_bits * SUBSET_PRODS_TRIPLE_TERMS(q);
  return leaf + triples;
}

/**
 * B2A_ROUNDS(M, k_out)
 *
 * @customfunction
 */
function B2A_ROUNDS(M, k_out) {
  return _ACTIVE(M, k_out) ? 1 : 0;
}

/**
 * B2A_ONLINE(M, k_out)
 *
 * One opened bit per lifted bit.
 *
 * @customfunction
 */
function B2A_ONLINE(M, k_out) {
  return _ACTIVE(M, k_out) ? _NUM(M) : 0;
}

/**
 * B2A_STORAGE(M, k_out)
 *
 * One Z_2 mask bit plus one Z_k output mask.
 *
 * @customfunction
 */
function B2A_STORAGE(M, k_out) {
  return _ACTIVE(M, k_out) ? _NUM(M) * (1 + _NUM(k_out)) : 0;
}

/**
 * B2A_OFFLINE_COMM(M, k_out)
 *
 * Dealer-supplied generic B2A material; no function-specific preprocessing comm.
 *
 * @customfunction
 */
function B2A_OFFLINE_COMM(M, k_out) {
  return 0;
}

/**
 * SHIFTED_TABLE_DIRECT_ROUNDS(M, q, table_bits)
 *
 * Generic q-bit masked lookup with table entries in Z_{table_bits}.
 *
 * @customfunction
 */
function SHIFTED_TABLE_DIRECT_ROUNDS(M, q, table_bits) {
  return _ACTIVE(M, q, table_bits) ? 1 : 0;
}

/**
 * SHIFTED_TABLE_DIRECT_ONLINE(M, q, table_bits)
 *
 * @customfunction
 */
function SHIFTED_TABLE_DIRECT_ONLINE(M, q, table_bits) {
  return _ACTIVE(M, q, table_bits) ? _NUM(M) * _POS(q) : 0;
}

/**
 * SHIFTED_TABLE_DIRECT_STORAGE(M, q, table_bits)
 *
 * Stores q mask bits plus a shifted table with 2^q entries.
 *
 * @customfunction
 */
function SHIFTED_TABLE_DIRECT_STORAGE(M, q, table_bits) {
  if (!_ACTIVE(M, q, table_bits)) return 0;
  return _NUM(M) * (_POS(q) + _NUM(table_bits) * _POW2(q)) +
    SUBSET_PRODS_SCRATCH_STORAGE(M, q, q, table_bits);
}

/**
 * SHIFTED_TABLE_DIRECT_OFFLINE_COMM(M, q, table_bits)
 *
 * @customfunction
 */
function SHIFTED_TABLE_DIRECT_OFFLINE_COMM(M, q, table_bits) {
  return _ACTIVE(M, q, table_bits) ? OPEN_COST(M, q, table_bits) : 0;
}

/**
 * SHIFTED_TABLE_BITS_ROUNDS(M, q, k_out)
 *
 * q-bit masked lookup into Z_2, followed by B2A to Z_{k_out}.
 *
 * @customfunction
 */
function SHIFTED_TABLE_BITS_ROUNDS(M, q, k_out) {
  return _ACTIVE(M, q, k_out) ? 2 : 0;
}

/**
 * SHIFTED_TABLE_BITS_ONLINE(M, q, k_out)
 *
 * @customfunction
 */
function SHIFTED_TABLE_BITS_ONLINE(M, q, k_out) {
  return _ACTIVE(M, q, k_out) ? _NUM(M) * (_POS(q) + 1) : 0;
}

/**
 * SHIFTED_TABLE_BITS_STORAGE(M, q, k_out)
 *
 * Stores q mask bits, a one-bit shifted table, and one B2A instance.
 *
 * @customfunction
 */
function SHIFTED_TABLE_BITS_STORAGE(M, q, k_out) {
  if (!_ACTIVE(M, q, k_out)) return 0;
  return _NUM(M) * (_POS(q) + _POW2(q) + 1 + _NUM(k_out)) +
    SUBSET_PRODS_SCRATCH_STORAGE(M, q, q, 1);
}

/**
 * SHIFTED_TABLE_BITS_OFFLINE_COMM(M, q, k_out)
 *
 * @customfunction
 */
function SHIFTED_TABLE_BITS_OFFLINE_COMM(M, q, k_out) {
  return _ACTIVE(M, q, k_out) ? OPEN_COST(M, q, 1) : 0;
}

/**
 * SIGN_TABLE_STORAGE(M, digit_bits, helper_bits)
 *
 * Shifted Sign table for one digit. helper_bits is c.
 *
 * @customfunction
 */
function SIGN_TABLE_STORAGE(M, digit_bits, helper_bits) {
  return _ACTIVE(M, digit_bits, helper_bits)
    ? _NUM(M) * _NUM(helper_bits) * _POW2(digit_bits) +
        SUBSET_PRODS_SCRATCH_STORAGE(M, digit_bits, helper_bits, helper_bits)
    : 0;
}

/**
 * SIGN_TABLE_OFFLINE_COMM(M, digit_bits, helper_bits)
 *
 * @customfunction
 */
function SIGN_TABLE_OFFLINE_COMM(M, digit_bits, helper_bits) {
  return _ACTIVE(M, digit_bits, helper_bits) ? OPEN_COST(M, digit_bits, helper_bits) : 0;
}

/**
 * SMALL_LTZ_DIRECT_*: direct q-bit ModLTZ / small LTZ helper.
 *
 * @customfunction
 */
function SMALL_LTZ_DIRECT_ROUNDS(M, q, table_bits) {
  return SHIFTED_TABLE_DIRECT_ROUNDS(M, q, table_bits);
}

/** @customfunction */
function SMALL_LTZ_DIRECT_ONLINE(M, q, table_bits) {
  return SHIFTED_TABLE_DIRECT_ONLINE(M, q, table_bits);
}

/** @customfunction */
function SMALL_LTZ_DIRECT_STORAGE(M, q, table_bits) {
  return SHIFTED_TABLE_DIRECT_STORAGE(M, q, table_bits);
}

/** @customfunction */
function SMALL_LTZ_DIRECT_OFFLINE_COMM(M, q, table_bits) {
  return SHIFTED_TABLE_DIRECT_OFFLINE_COMM(M, q, table_bits);
}

/**
 * SMALL_LTZ_BITS_*: one-bit q-bit ModLTZ / small LTZ helper plus B2A.
 *
 * @customfunction
 */
function SMALL_LTZ_BITS_ROUNDS(M, q, k_out) {
  return SHIFTED_TABLE_BITS_ROUNDS(M, q, k_out);
}

/** @customfunction */
function SMALL_LTZ_BITS_ONLINE(M, q, k_out) {
  return SHIFTED_TABLE_BITS_ONLINE(M, q, k_out);
}

/** @customfunction */
function SMALL_LTZ_BITS_STORAGE(M, q, k_out) {
  return SHIFTED_TABLE_BITS_STORAGE(M, q, k_out);
}

/** @customfunction */
function SMALL_LTZ_BITS_OFFLINE_COMM(M, q, k_out) {
  return SHIFTED_TABLE_BITS_OFFLINE_COMM(M, q, k_out);
}

function _LTRAND_DIGIT_COMM(M, ell, digit_bits) {
  const c = HELPER_BITS(ell, digit_bits);
  return _NUM(M) * c * DIGIT_SUBSET_OPEN_SUM(ell, digit_bits);
}

function _LTRAND_SCRATCH(M, ell, digit_bits, small_table_bits, k_in) {
  M = _NUM(M);
  ell = _POS(ell);
  const c = HELPER_BITS(ell, digit_bits);
  const ideal = M * (_NUM(k_in) + 2 * _NUM(small_table_bits));
  const digitLeaves = M * ell * (c + (_NUM(k_in) === c ? 0 : _NUM(k_in)));
  const smallLeaves = M * c * (_NUM(small_table_bits) + (c === _NUM(small_table_bits) ? 0 : c));
  const triples = M * (c * DIGIT_SUBSET_TRIPLE_TERM_SUM(ell, digit_bits) + _NUM(small_table_bits) * SUBSET_PRODS_TRIPLE_TERMS(c));
  return ideal + digitLeaves + smallLeaves + triples;
}

function _LTRAND_OUTER_SCRATCH(M, ell, digit_bits, k_in) {
  M = _NUM(M);
  ell = _POS(ell);
  const c = HELPER_BITS(ell, digit_bits);
  const ideal = M * (_NUM(k_in) + 2);
  const digitLeaves = M * ell * (c + (_NUM(k_in) === c ? 0 : _NUM(k_in)));
  const triples = M * c * DIGIT_SUBSET_TRIPLE_TERM_SUM(ell, digit_bits);
  return ideal + digitLeaves + triples;
}

/**
 * LTRAND_OUTER_OFFLINE_COMM(M, ell, digit_bits)
 *
 * Only the digit Sign-table part, without the final ModLTZ helper.
 *
 * @customfunction
 */
function LTRAND_OUTER_OFFLINE_COMM(M, ell, digit_bits) {
  return _ACTIVE(M, ell, digit_bits) ? _LTRAND_DIGIT_COMM(M, ell, digit_bits) : 0;
}

/**
 * LTRAND_DIRECT_ROUNDS(M, k_in, ell, digit_bits, m_out)
 *
 * @customfunction
 */
function LTRAND_DIRECT_ROUNDS(M, k_in, ell, digit_bits, m_out) {
  return _ACTIVE(M, k_in, ell, digit_bits, m_out) ? 2 : 0;
}

/**
 * LTRAND_DIRECT_ONLINE(M, k_in, ell, digit_bits, m_out)
 *
 * Opens one k_in-bit value and one c-bit helper.
 *
 * @customfunction
 */
function LTRAND_DIRECT_ONLINE(M, k_in, ell, digit_bits, m_out) {
  if (!_ACTIVE(M, k_in, ell, digit_bits, m_out)) return 0;
  return _NUM(M) * (_NUM(k_in) + HELPER_BITS(ell, digit_bits));
}

/**
 * LTRAND_DIRECT_STORAGE(M, k_in, ell, digit_bits, m_out)
 *
 * @customfunction
 */
function LTRAND_DIRECT_STORAGE(M, k_in, ell, digit_bits, m_out) {
  if (!_ACTIVE(M, k_in, ell, digit_bits, m_out)) return 0;
  const c = HELPER_BITS(ell, digit_bits);
  return (
    _NUM(M) * (_NUM(k_in) + 2 * _NUM(m_out) + c * DIGIT_DOMAIN_SUM(ell, digit_bits)) +
    _NUM(M) * (c + _NUM(m_out) * _POW2(c)) +
    _LTRAND_SCRATCH(M, ell, digit_bits, m_out, k_in)
  );
}

/**
 * LTRAND_DIRECT_OFFLINE_COMM(M, k_in, ell, digit_bits, m_out)
 *
 * @customfunction
 */
function LTRAND_DIRECT_OFFLINE_COMM(M, k_in, ell, digit_bits, m_out) {
  if (!_ACTIVE(M, k_in, ell, digit_bits, m_out)) return 0;
  const c = HELPER_BITS(ell, digit_bits);
  return _LTRAND_DIGIT_COMM(M, ell, digit_bits) + OPEN_COST(M, c, m_out);
}

/**
 * LTRAND_LOW_ROUNDS(M, k_in, ell, digit_bits, m_out)
 *
 * Low-storage final ModLTZ in Z_2 plus B2A to Z_{m_out}.
 *
 * @customfunction
 */
function LTRAND_LOW_ROUNDS(M, k_in, ell, digit_bits, m_out) {
  return _ACTIVE(M, k_in, ell, digit_bits, m_out) ? 3 : 0;
}

/** @customfunction */
function LTRAND_LOW_ONLINE(M, k_in, ell, digit_bits, m_out) {
  if (!_ACTIVE(M, k_in, ell, digit_bits, m_out)) return 0;
  return _NUM(M) * (_NUM(k_in) + HELPER_BITS(ell, digit_bits) + 1);
}

/** @customfunction */
function LTRAND_LOW_STORAGE(M, k_in, ell, digit_bits, m_out) {
  if (!_ACTIVE(M, k_in, ell, digit_bits, m_out)) return 0;
  const c = HELPER_BITS(ell, digit_bits);
  return (
    _NUM(M) * (_NUM(k_in) + 2 * _NUM(m_out) + c * DIGIT_DOMAIN_SUM(ell, digit_bits)) +
    _NUM(M) * (c + _POW2(c) + 1 + _NUM(m_out)) +
    _LTRAND_SCRATCH(M, ell, digit_bits, 1, k_in)
  );
}

/** @customfunction */
function LTRAND_LOW_OFFLINE_COMM(M, k_in, ell, digit_bits, m_out) {
  if (!_ACTIVE(M, k_in, ell, digit_bits, m_out)) return 0;
  const c = HELPER_BITS(ell, digit_bits);
  return _LTRAND_DIGIT_COMM(M, ell, digit_bits) + OPEN_COST(M, c, 1);
}

/**
 * TR_REDUCED_EXACT_* = TR_{k,f}; set ell=f and k_out=k-f. Uses low-storage LTRand.
 *
 * @customfunction
 */
function TR_REDUCED_EXACT_ROUNDS(M, k_in, ell, digit_bits, k_out) {
  return LTRAND_LOW_ROUNDS(M, k_in, ell, EXACT_TRUNC_DIGIT_BITS(ell, digit_bits), k_out);
}

/** @customfunction */
function TR_REDUCED_EXACT_ONLINE(M, k_in, ell, digit_bits, k_out) {
  return LTRAND_LOW_ONLINE(M, k_in, ell, EXACT_TRUNC_DIGIT_BITS(ell, digit_bits), k_out);
}

/** @customfunction */
function TR_REDUCED_EXACT_STORAGE(M, k_in, ell, digit_bits, k_out) {
  return LTRAND_LOW_STORAGE(M, k_in, ell, EXACT_TRUNC_DIGIT_BITS(ell, digit_bits), k_out);
}

/** @customfunction */
function TR_REDUCED_EXACT_OFFLINE_COMM(M, k_in, ell, digit_bits, k_out) {
  return LTRAND_LOW_OFFLINE_COMM(M, k_in, ell, EXACT_TRUNC_DIGIT_BITS(ell, digit_bits), k_out);
}

/**
 * TRUNC_EXACT_DIRECT_*: same-ring exact truncation using direct final ModLTZ.
 *
 * @customfunction
 */
function TRUNC_EXACT_DIRECT_ROUNDS(M, k_in, ell, digit_bits) {
  return LTRAND_DIRECT_ROUNDS(M, k_in, ell, digit_bits, k_in);
}

/** @customfunction */
function TRUNC_EXACT_DIRECT_ONLINE(M, k_in, ell, digit_bits) {
  return LTRAND_DIRECT_ONLINE(M, k_in, ell, digit_bits, k_in);
}

/** @customfunction */
function TRUNC_EXACT_DIRECT_STORAGE(M, k_in, ell, digit_bits) {
  return LTRAND_DIRECT_STORAGE(M, k_in, ell, digit_bits, k_in);
}

/** @customfunction */
function TRUNC_EXACT_DIRECT_OFFLINE_COMM(M, k_in, ell, digit_bits) {
  return LTRAND_DIRECT_OFFLINE_COMM(M, k_in, ell, digit_bits, k_in);
}

/**
 * TRUNC_EXACT_LOW_*: same-ring exact truncation using one-bit final ModLTZ+B2A.
 *
 * @customfunction
 */
function TRUNC_EXACT_LOW_ROUNDS(M, k_in, ell, digit_bits) {
  return LTRAND_LOW_ROUNDS(M, k_in, ell, digit_bits, k_in);
}

/** @customfunction */
function TRUNC_EXACT_LOW_ONLINE(M, k_in, ell, digit_bits) {
  return LTRAND_LOW_ONLINE(M, k_in, ell, digit_bits, k_in);
}

/** @customfunction */
function TRUNC_EXACT_LOW_STORAGE(M, k_in, ell, digit_bits) {
  return LTRAND_LOW_STORAGE(M, k_in, ell, digit_bits, k_in);
}

/** @customfunction */
function TRUNC_EXACT_LOW_OFFLINE_COMM(M, k_in, ell, digit_bits) {
  return LTRAND_LOW_OFFLINE_COMM(M, k_in, ell, digit_bits, k_in);
}

/**
 * Common MPC arithmetic helpers used by the full GPT2 audit sheet.
 * These are not Section 4 preprocessed-selection primitives; they are included
 * so the audit sheet can sum the full inference path without opaque formulas.
 */

/** @customfunction */
function LOCAL_TRUNC_ROUNDS(M, k_in) {
  return 0;
}

/** @customfunction */
function LOCAL_TRUNC_ONLINE(M, k_in) {
  return 0;
}

/** @customfunction */
function LOCAL_TRUNC_STORAGE(M, k_in) {
  return 0;
}

/** @customfunction */
function LOCAL_TRUNC_OFFLINE_COMM(M, k_in) {
  return 0;
}

/** @customfunction */
function PROB_TRUNC_ROUNDS(M, k_in) {
  return _ACTIVE(M, k_in) ? 1 : 0;
}

/** @customfunction */
function PROB_TRUNC_ONLINE(M, k_in) {
  return _ACTIVE(M, k_in) ? _NUM(M) * _NUM(k_in) : 0;
}

/** @customfunction */
function PROB_TRUNC_STORAGE(M, k_in) {
  return _ACTIVE(M, k_in) ? 2 * _NUM(M) * _NUM(k_in) : 0;
}

/** @customfunction */
function PROB_TRUNC_OFFLINE_COMM(M, k_in) {
  return 0;
}

function _MODE(mode) {
  return String(mode).replace(/^"|"$/g, "").toLowerCase();
}

/** @customfunction */
function EXACT_TRUNC_DIGIT_BITS(ell, digit_bits) {
  ell = _NUM(ell);
  if (ell === 12) return 3;
  if (ell === 7 || ell === 15 || ell === 18 || ell === 24 || ell === 25) return 4;
  return _NUM(digit_bits);
}

/** @customfunction */
function MODE_TRUNC_ROUNDS(M, k_in, ell, digit_bits, mode, use_b2a) {
  mode = _MODE(mode);
  if (mode === "local") return LOCAL_TRUNC_ROUNDS(M, k_in);
  if (mode === "probabilistic") return PROB_TRUNC_ROUNDS(M, k_in);
  if (mode === "exact") return TRUNC_EXACT_LOW_ROUNDS(M, k_in, ell, EXACT_TRUNC_DIGIT_BITS(ell, digit_bits));
  return 0;
}

/** @customfunction */
function MODE_TRUNC_ONLINE(M, k_in, ell, digit_bits, mode, use_b2a) {
  mode = _MODE(mode);
  if (mode === "local") return LOCAL_TRUNC_ONLINE(M, k_in);
  if (mode === "probabilistic") return PROB_TRUNC_ONLINE(M, k_in);
  if (mode === "exact") return TRUNC_EXACT_LOW_ONLINE(M, k_in, ell, EXACT_TRUNC_DIGIT_BITS(ell, digit_bits));
  return 0;
}

/** @customfunction */
function MODE_TRUNC_STORAGE(M, k_in, ell, digit_bits, mode, use_b2a) {
  mode = _MODE(mode);
  if (mode === "local") return LOCAL_TRUNC_STORAGE(M, k_in);
  if (mode === "probabilistic") return PROB_TRUNC_STORAGE(M, k_in);
  if (mode === "exact") return TRUNC_EXACT_LOW_STORAGE(M, k_in, ell, EXACT_TRUNC_DIGIT_BITS(ell, digit_bits));
  return 0;
}

/** @customfunction */
function MODE_TRUNC_OFFLINE_COMM(M, k_in, ell, digit_bits, mode, use_b2a) {
  mode = _MODE(mode);
  if (mode === "local") return LOCAL_TRUNC_OFFLINE_COMM(M, k_in);
  if (mode === "probabilistic") return PROB_TRUNC_OFFLINE_COMM(M, k_in);
  if (mode === "exact") return TRUNC_EXACT_LOW_OFFLINE_COMM(M, k_in, ell, EXACT_TRUNC_DIGIT_BITS(ell, digit_bits));
  return 0;
}

/** @customfunction */
function MUL_ROUNDS(M, k_in) {
  return _ACTIVE(M, k_in) ? 1 : 0;
}

/** @customfunction */
function MUL_ONLINE(M, k_in) {
  return _ACTIVE(M, k_in) ? 2 * _NUM(M) * _NUM(k_in) : 0;
}

/** @customfunction */
function MUL_STORAGE(M, k_in) {
  return _ACTIVE(M, k_in) ? 3 * _NUM(M) * _NUM(k_in) : 0;
}

/** @customfunction */
function MUL_OFFLINE_COMM(M, k_in) {
  return 0;
}

/** @customfunction */
function MUL3_ROUNDS(M, k_in) {
  return _ACTIVE(M, k_in) ? 1 : 0;
}

/** @customfunction */
function MUL3_ONLINE(M, k_in) {
  return _ACTIVE(M, k_in) ? 3 * _NUM(M) * _NUM(k_in) : 0;
}

/** @customfunction */
function MUL3_STORAGE(M, k_in) {
  return _ACTIVE(M, k_in) ? 7 * _NUM(M) * _NUM(k_in) : 0;
}

/** @customfunction */
function MUL3_OFFLINE_COMM(M, k_in) {
  return 0;
}

/** @customfunction */
function MUL_MIXED_ROUNDS(M, k_in, pair_count, triple_count) {
  return _ACTIVE(M, k_in) ? 1 : 0;
}

/** @customfunction */
function MUL_MIXED_ONLINE(M, k_in, pair_count, triple_count) {
  if (!_ACTIVE(M, k_in)) return 0;
  return ((2 * _NUM(pair_count)) + (3 * _NUM(triple_count))) * _NUM(M) * _NUM(k_in);
}

/** @customfunction */
function MUL_MIXED_STORAGE(M, k_in, pair_count, triple_count) {
  if (!_ACTIVE(M, k_in)) return 0;
  return ((3 * _NUM(pair_count)) + (7 * _NUM(triple_count))) * _NUM(M) * _NUM(k_in);
}

/** @customfunction */
function MUL_MIXED_OFFLINE_COMM(M, k_in, pair_count, triple_count) {
  return 0;
}

/** @customfunction */
function DOT_SQUARE_ROUNDS(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? 1 : 0;
}

/** @customfunction */
function DOT_SQUARE_ONLINE(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? _NUM(M) * _NUM(vec_len) * _NUM(k_in) : 0;
}

/** @customfunction */
function DOT_SQUARE_STORAGE(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? _NUM(M) * (_NUM(vec_len) + 1) * _NUM(k_in) : 0;
}

/** @customfunction */
function DOT_SQUARE_OFFLINE_COMM(M, vec_len, k_in) {
  return 0;
}

/** @customfunction */
function VEC_SCALAR_VEC_ROUNDS(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? 1 : 0;
}

/** @customfunction */
function VEC_SCALAR_VEC_ONLINE(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? _NUM(M) * ((2 * _NUM(vec_len) * _NUM(k_in)) + _NUM(k_in)) : 0;
}

/** @customfunction */
function VEC_SCALAR_VEC_STORAGE(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? _NUM(M) * ((6 * _NUM(vec_len) * _NUM(k_in)) + _NUM(k_in)) : 0;
}

/** @customfunction */
function VEC_SCALAR_VEC_OFFLINE_COMM(M, vec_len, k_in) {
  return 0;
}

/** @customfunction */
function VEC_SCALAR_ROUNDS(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? 1 : 0;
}

/** @customfunction */
function VEC_SCALAR_ONLINE(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? _NUM(M) * ((_NUM(vec_len) * _NUM(k_in)) + _NUM(k_in)) : 0;
}

/** @customfunction */
function VEC_SCALAR_STORAGE(M, vec_len, k_in) {
  return _ACTIVE(M, vec_len, k_in) ? _NUM(M) * ((2 * _NUM(vec_len) * _NUM(k_in)) + _NUM(k_in)) : 0;
}

/** @customfunction */
function VEC_SCALAR_OFFLINE_COMM(M, vec_len, k_in) {
  return 0;
}

/** @customfunction */
function MATMUL_SECRET_ROUNDS(left_numel, right_numel, out_numel, k_in) {
  return _ACTIVE(left_numel, right_numel, out_numel, k_in) ? 1 : 0;
}

/** @customfunction */
function MATMUL_SECRET_ONLINE(left_numel, right_numel, out_numel, k_in) {
  return _ACTIVE(left_numel, right_numel, out_numel, k_in) ? (_NUM(left_numel) + _NUM(right_numel)) * _NUM(k_in) : 0;
}

/** @customfunction */
function MATMUL_SECRET_STORAGE(left_numel, right_numel, out_numel, k_in) {
  return _ACTIVE(left_numel, right_numel, out_numel, k_in) ? (_NUM(left_numel) + _NUM(right_numel) + _NUM(out_numel)) * _NUM(k_in) : 0;
}

/** @customfunction */
function MATMUL_SECRET_OFFLINE_COMM(left_numel, right_numel, out_numel, k_in) {
  return 0;
}

/** @customfunction */
function MATMUL_STATIC_RIGHT_ROUNDS(left_numel, right_numel, out_numel, k_in) {
  return _ACTIVE(left_numel, right_numel, out_numel, k_in) ? 1 : 0;
}

/** @customfunction */
function MATMUL_STATIC_RIGHT_ONLINE(left_numel, right_numel, out_numel, k_in) {
  return _ACTIVE(left_numel, right_numel, out_numel, k_in) ? _NUM(left_numel) * _NUM(k_in) : 0;
}

/** @customfunction */
function MATMUL_STATIC_RIGHT_STORAGE(left_numel, right_numel, out_numel, k_in) {
  return _ACTIVE(left_numel, right_numel, out_numel, k_in) ? (_NUM(left_numel) + 2 * _NUM(right_numel) + _NUM(out_numel)) * _NUM(k_in) : 0;
}

/** @customfunction */
function MATMUL_STATIC_RIGHT_OFFLINE_COMM(left_numel, right_numel, out_numel, k_in) {
  return _ACTIVE(left_numel, right_numel, out_numel, k_in) ? _NUM(right_numel) * _NUM(k_in) : 0;
}

/**
 * LT_*: public-threshold comparison LT_k(x; tau), output in Z_{k_out}.
 *
 * Cost is one LTRand_{k_in-1,1} instance plus one B2A lift to Z_{k_out}.
 *
 * @customfunction
 */
function LT_ROUNDS(M, k_in, digit_bits, k_out) {
  return _ACTIVE(M, k_in, digit_bits, k_out) ? 3 : 0;
}

/** @customfunction */
function LT_ONLINE(M, k_in, digit_bits, k_out) {
  if (!_ACTIVE(M, k_in, digit_bits, k_out)) return 0;
  const ell = _POS(k_in) - 1;
  return LTRAND_DIRECT_ONLINE(M, k_in, ell, digit_bits, 1) + B2A_ONLINE(M, k_out);
}

/** @customfunction */
function LT_STORAGE(M, k_in, digit_bits, k_out) {
  if (!_ACTIVE(M, k_in, digit_bits, k_out)) return 0;
  const ell = _POS(k_in) - 1;
  return LTRAND_DIRECT_STORAGE(M, k_in, ell, digit_bits, 1) + B2A_STORAGE(M, k_out);
}

/** @customfunction */
function LT_OFFLINE_COMM(M, k_in, digit_bits, k_out) {
  if (!_ACTIVE(M, k_in, digit_bits, k_out)) return 0;
  const ell = _POS(k_in) - 1;
  return LTRAND_DIRECT_OFFLINE_COMM(M, k_in, ell, digit_bits, 1);
}

/**
 * LTZ_* aliases. LTZ is LT with public threshold 0, so the cost is identical.
 *
 * @customfunction
 */
function LTZ_ROUNDS(M, k_in, digit_bits, k_out) {
  return LT_ROUNDS(M, k_in, digit_bits, k_out);
}

/** @customfunction */
function LTZ_ONLINE(M, k_in, digit_bits, k_out) {
  return LT_ONLINE(M, k_in, digit_bits, k_out);
}

/** @customfunction */
function LTZ_STORAGE(M, k_in, digit_bits, k_out) {
  return LT_STORAGE(M, k_in, digit_bits, k_out);
}

/** @customfunction */
function LTZ_OFFLINE_COMM(M, k_in, digit_bits, k_out) {
  return LT_OFFLINE_COMM(M, k_in, digit_bits, k_out);
}

/**
 * SHARED_OUTER_INTERVAL_*: compare one secret to many public thresholds.
 *
 * threshold_count is the number of public thresholds.
 *
 * @customfunction
 */
function SHARED_OUTER_INTERVAL_ROUNDS(M, threshold_count, compare_bits, digit_bits, k_out) {
  return _ACTIVE(M, threshold_count, compare_bits, digit_bits, k_out) ? 3 : 0;
}

/** @customfunction */
function SHARED_OUTER_INTERVAL_ONLINE(M, threshold_count, compare_bits, digit_bits, k_out) {
  if (!_ACTIVE(M, threshold_count, compare_bits, digit_bits, k_out)) return 0;
  const c = HELPER_BITS(_POS(compare_bits) - 1, digit_bits);
  return _NUM(M) * _NUM(compare_bits) + _NUM(threshold_count) * _NUM(M) * c + _NUM(threshold_count) * _NUM(M);
}

/** @customfunction */
function SHARED_OUTER_INTERVAL_STORAGE(M, threshold_count, compare_bits, digit_bits, k_out) {
  if (!_ACTIVE(M, threshold_count, compare_bits, digit_bits, k_out)) return 0;
  const ell = _POS(compare_bits) - 1;
  const c = HELPER_BITS(ell, digit_bits);
  return (
    _NUM(M) * _NUM(compare_bits) +
    2 * _NUM(M) +
    _NUM(M) * c * DIGIT_DOMAIN_SUM(ell, digit_bits) +
    _NUM(threshold_count) * _NUM(M) * (c + _POW2(c)) +
    _NUM(threshold_count) * _NUM(M) * (1 + _NUM(k_out)) +
    _LTRAND_OUTER_SCRATCH(M, ell, digit_bits, compare_bits) +
    _NUM(threshold_count) * SUBSET_PRODS_SCRATCH_STORAGE(M, c, c, 1)
  );
}

/** @customfunction */
function SHARED_OUTER_INTERVAL_OFFLINE_COMM(M, threshold_count, compare_bits, digit_bits, k_out) {
  if (!_ACTIVE(M, threshold_count, compare_bits, digit_bits, k_out)) return 0;
  const ell = _POS(compare_bits) - 1;
  const c = HELPER_BITS(ell, digit_bits);
  return LTRAND_OUTER_OFFLINE_COMM(M, ell, digit_bits) + _NUM(threshold_count) * OPEN_COST(M, c, 1);
}

/**
 * SELECT_INTERVAL_OUTER_* aliases.
 *
 * @customfunction
 */
function SELECT_INTERVAL_OUTER_ROUNDS(M, threshold_count, compare_bits, digit_bits, k_out) {
  return SHARED_OUTER_INTERVAL_ROUNDS(M, threshold_count, compare_bits, digit_bits, k_out);
}

/** @customfunction */
function SELECT_INTERVAL_OUTER_ONLINE(M, threshold_count, compare_bits, digit_bits, k_out) {
  return SHARED_OUTER_INTERVAL_ONLINE(M, threshold_count, compare_bits, digit_bits, k_out);
}

/** @customfunction */
function SELECT_INTERVAL_OUTER_STORAGE(M, threshold_count, compare_bits, digit_bits, k_out) {
  return SHARED_OUTER_INTERVAL_STORAGE(M, threshold_count, compare_bits, digit_bits, k_out);
}

/** @customfunction */
function SELECT_INTERVAL_OUTER_OFFLINE_COMM(M, threshold_count, compare_bits, digit_bits, k_out) {
  return SHARED_OUTER_INTERVAL_OFFLINE_COMM(M, threshold_count, compare_bits, digit_bits, k_out);
}

/**
 * EVAL_POINT_DIRECT_*: PrepPoint/EvalPoint returning one arithmetic bit in Z_m.
 *
 * @customfunction
 */
function EVAL_POINT_DIRECT_ROUNDS(M, input_bits, m_out) {
  return SHIFTED_TABLE_DIRECT_ROUNDS(M, input_bits, m_out);
}

/** @customfunction */
function EVAL_POINT_DIRECT_ONLINE(M, input_bits, m_out) {
  return SHIFTED_TABLE_DIRECT_ONLINE(M, input_bits, m_out);
}

/** @customfunction */
function EVAL_POINT_DIRECT_STORAGE(M, input_bits, m_out) {
  return SHIFTED_TABLE_DIRECT_STORAGE(M, input_bits, m_out);
}

/** @customfunction */
function EVAL_POINT_DIRECT_OFFLINE_COMM(M, input_bits, m_out) {
  return SHIFTED_TABLE_DIRECT_OFFLINE_COMM(M, input_bits, m_out);
}

/**
 * EVAL_POINT_BITS_*: one-bit point vector plus B2A to Z_m.
 *
 * @customfunction
 */
function EVAL_POINT_BITS_ROUNDS(M, input_bits, m_out) {
  return SHIFTED_TABLE_BITS_ROUNDS(M, input_bits, m_out);
}

/** @customfunction */
function EVAL_POINT_BITS_ONLINE(M, input_bits, m_out) {
  return SHIFTED_TABLE_BITS_ONLINE(M, input_bits, m_out);
}

/** @customfunction */
function EVAL_POINT_BITS_STORAGE(M, input_bits, m_out) {
  return SHIFTED_TABLE_BITS_STORAGE(M, input_bits, m_out);
}

/** @customfunction */
function EVAL_POINT_BITS_OFFLINE_COMM(M, input_bits, m_out) {
  return SHIFTED_TABLE_BITS_OFFLINE_COMM(M, input_bits, m_out);
}

/**
 * DENSE_LUT_DIRECT_*: small-domain dense public function G:[2^a] -> Z_k.
 *
 * output_count is the number of independent scalar outputs selected by
 * the same opened masked index. Use output_count=1 for scalar PointEval/LUT.
 *
 * @customfunction
 */
function DENSE_LUT_DIRECT_ROUNDS(M, input_bits, k_out, output_count) {
  output_count = output_count === undefined ? 1 : output_count;
  return _ACTIVE(M, input_bits, k_out, output_count) ? 1 : 0;
}

/** @customfunction */
function DENSE_LUT_DIRECT_ONLINE(M, input_bits, k_out, output_count) {
  output_count = output_count === undefined ? 1 : output_count;
  return _ACTIVE(M, input_bits, k_out, output_count) ? _NUM(M) * _POS(input_bits) : 0;
}

/** @customfunction */
function DENSE_LUT_DIRECT_STORAGE(M, input_bits, k_out, output_count) {
  output_count = output_count === undefined ? 1 : output_count;
  if (!_ACTIVE(M, input_bits, k_out, output_count)) return 0;
  return _NUM(M) * (_POS(input_bits) + _NUM(output_count) * _NUM(k_out) * _POW2(input_bits)) +
    SUBSET_PRODS_SCRATCH_STORAGE(M, input_bits, input_bits, k_out);
}

/** @customfunction */
function DENSE_LUT_DIRECT_OFFLINE_COMM(M, input_bits, k_out, output_count) {
  output_count = output_count === undefined ? 1 : output_count;
  return _ACTIVE(M, input_bits, k_out, output_count) ? _NUM(M) * _NUM(k_out) * SUBSET_PRODS_OPEN(input_bits) : 0;
}

/**
 * DENSE_LUT_BITS_*: small-domain bit-valued table(s), each lifted with B2A.
 *
 * @customfunction
 */
function DENSE_LUT_BITS_ROUNDS(M, input_bits, output_count, k_out) {
  output_count = output_count === undefined ? 1 : output_count;
  return _ACTIVE(M, input_bits, output_count, k_out) ? 2 : 0;
}

/** @customfunction */
function DENSE_LUT_BITS_ONLINE(M, input_bits, output_count, k_out) {
  output_count = output_count === undefined ? 1 : output_count;
  return _ACTIVE(M, input_bits, output_count, k_out) ? _NUM(M) * (_POS(input_bits) + _NUM(output_count)) : 0;
}

/** @customfunction */
function DENSE_LUT_BITS_STORAGE(M, input_bits, output_count, k_out) {
  output_count = output_count === undefined ? 1 : output_count;
  if (!_ACTIVE(M, input_bits, output_count, k_out)) return 0;
  return _NUM(M) * (_POS(input_bits) + _NUM(output_count) * _POW2(input_bits) + _NUM(output_count) * (1 + _NUM(k_out))) +
    SUBSET_PRODS_SCRATCH_STORAGE(M, input_bits, input_bits, 1);
}

/** @customfunction */
function DENSE_LUT_BITS_OFFLINE_COMM(M, input_bits, output_count, k_out) {
  output_count = output_count === undefined ? 1 : output_count;
  return _ACTIVE(M, input_bits, output_count, k_out) ? _NUM(M) * SUBSET_PRODS_OPEN(input_bits) : 0;
}

/**
 * DENSE_LUT_SELECTOR_B2A_*: store the one-hot point selector, B2A every
 * selector coordinate, then take the public linear combination locally.
 *
 * @customfunction
 */
function DENSE_LUT_SELECTOR_B2A_ROUNDS(M, input_bits, k_out) {
  return _ACTIVE(M, input_bits, k_out) ? 2 : 0;
}

/** @customfunction */
function DENSE_LUT_SELECTOR_B2A_ONLINE(M, input_bits, k_out) {
  return _ACTIVE(M, input_bits, k_out) ? _NUM(M) * (_POS(input_bits) + _POW2(input_bits)) : 0;
}

/** @customfunction */
function DENSE_LUT_SELECTOR_B2A_STORAGE(M, input_bits, k_out) {
  if (!_ACTIVE(M, input_bits, k_out)) return 0;
  const domain = _POW2(input_bits);
  return _NUM(M) * (_POS(input_bits) + domain + domain * (1 + _NUM(k_out))) +
    SUBSET_PRODS_SCRATCH_STORAGE(M, input_bits, input_bits, 1);
}

/** @customfunction */
function DENSE_LUT_SELECTOR_B2A_OFFLINE_COMM(M, input_bits, k_out) {
  return _ACTIVE(M, input_bits, k_out) ? OPEN_COST(M, input_bits, 1) : 0;
}

/**
 * EXP_FACTOR_SELECTOR_B2A_*: two 4-bit point-selector tables used by the
 * selected radix-softmax exponent-factor path.
 *
 * @customfunction
 */
function EXP_FACTOR_SELECTOR_B2A_ROUNDS(M, k_out) {
  return _ACTIVE(M, k_out) ? DENSE_LUT_SELECTOR_B2A_ROUNDS(M, 4, k_out) : 0;
}

/** @customfunction */
function EXP_FACTOR_SELECTOR_B2A_ONLINE(M, k_out) {
  return _ACTIVE(M, k_out) ? 2 * DENSE_LUT_SELECTOR_B2A_ONLINE(M, 4, k_out) : 0;
}

/** @customfunction */
function EXP_FACTOR_SELECTOR_B2A_STORAGE(M, k_out) {
  return _ACTIVE(M, k_out) ? 2 * DENSE_LUT_SELECTOR_B2A_STORAGE(M, 4, k_out) : 0;
}

/** @customfunction */
function EXP_FACTOR_SELECTOR_B2A_OFFLINE_COMM(M, k_out) {
  return _ACTIVE(M, k_out) ? 2 * DENSE_LUT_SELECTOR_B2A_OFFLINE_COMM(M, 4, k_out) : 0;
}

/**
 * SELECT_INTERVAL_TINY_DIRECT_* aliases for tiny-domain interval maps.
 *
 * @customfunction
 */
function SELECT_INTERVAL_TINY_DIRECT_ROUNDS(M, input_bits, k_out, output_count) {
  return DENSE_LUT_DIRECT_ROUNDS(M, input_bits, k_out, output_count);
}

/** @customfunction */
function SELECT_INTERVAL_TINY_DIRECT_ONLINE(M, input_bits, k_out, output_count) {
  return DENSE_LUT_DIRECT_ONLINE(M, input_bits, k_out, output_count);
}

/** @customfunction */
function SELECT_INTERVAL_TINY_DIRECT_STORAGE(M, input_bits, k_out, output_count) {
  return DENSE_LUT_DIRECT_STORAGE(M, input_bits, k_out, output_count);
}

/** @customfunction */
function SELECT_INTERVAL_TINY_DIRECT_OFFLINE_COMM(M, input_bits, k_out, output_count) {
  return DENSE_LUT_DIRECT_OFFLINE_COMM(M, input_bits, k_out, output_count);
}

/**
 * SELECT_INTERVAL_TINY_BITS_* aliases for bit-valued tiny-domain interval maps.
 *
 * @customfunction
 */
function SELECT_INTERVAL_TINY_BITS_ROUNDS(M, input_bits, output_count, k_out) {
  return DENSE_LUT_BITS_ROUNDS(M, input_bits, output_count, k_out);
}

/** @customfunction */
function SELECT_INTERVAL_TINY_BITS_ONLINE(M, input_bits, output_count, k_out) {
  return DENSE_LUT_BITS_ONLINE(M, input_bits, output_count, k_out);
}

/** @customfunction */
function SELECT_INTERVAL_TINY_BITS_STORAGE(M, input_bits, output_count, k_out) {
  return DENSE_LUT_BITS_STORAGE(M, input_bits, output_count, k_out);
}

/** @customfunction */
function SELECT_INTERVAL_TINY_BITS_OFFLINE_COMM(M, input_bits, output_count, k_out) {
  return DENSE_LUT_BITS_OFFLINE_COMM(M, input_bits, output_count, k_out);
}

function _SPARSE_POINT_CHUNK_OPEN_SUM(word_bits, chunk_bits) {
  word_bits = _POS(word_bits);
  chunk_bits = _POS(chunk_bits);
  const d = DIGIT_COUNT(word_bits, chunk_bits);
  if (d <= 0) return 0;
  return (d - 1) * SUBSET_PRODS_OPEN(chunk_bits) + SUBSET_PRODS_OPEN(DIGIT_LAST(word_bits, chunk_bits));
}

function _SPARSE_POINT_CHUNK_DOMAIN_SUM(word_bits, chunk_bits) {
  return DIGIT_DOMAIN_SUM(word_bits, chunk_bits);
}

/**
 * SPARSE_POINT_SELECT_*: appendix extension for a small public set A.
 *
 * point_count = |A|. It outputs point_count equality indicators.
 *
 * @customfunction
 */
function SPARSE_POINT_SELECT_ROUNDS(M, word_bits, chunk_bits, point_count) {
  return _ACTIVE(M, word_bits, chunk_bits, point_count) ? 2 : 0;
}

/** @customfunction */
function SPARSE_POINT_SELECT_ONLINE(M, word_bits, chunk_bits, point_count) {
  if (!_ACTIVE(M, word_bits, chunk_bits, point_count)) return 0;
  const d = DIGIT_COUNT(word_bits, chunk_bits);
  const h = Math.ceil(Math.log2(d + 1));
  return _NUM(M) * (_POS(word_bits) + _NUM(point_count) * h);
}

/** @customfunction */
function SPARSE_POINT_SELECT_STORAGE(M, word_bits, chunk_bits, point_count) {
  if (!_ACTIVE(M, word_bits, chunk_bits, point_count)) return 0;
  const d = DIGIT_COUNT(word_bits, chunk_bits);
  const h = Math.ceil(Math.log2(d + 1));
  const chunk_part = _POS(word_bits) + h * _SPARSE_POINT_CHUNK_DOMAIN_SUM(word_bits, chunk_bits);
  const combiner_part = _NUM(point_count) * (h + _POS(word_bits) * _POW2(h));
  return _NUM(M) * (chunk_part + combiner_part);
}

/** @customfunction */
function SPARSE_POINT_SELECT_OFFLINE_COMM(M, word_bits, chunk_bits, point_count) {
  if (!_ACTIVE(M, word_bits, chunk_bits, point_count)) return 0;
  const d = DIGIT_COUNT(word_bits, chunk_bits);
  const h = Math.ceil(Math.log2(d + 1));
  return _NUM(M) * (h * _SPARSE_POINT_CHUNK_OPEN_SUM(word_bits, chunk_bits) + _NUM(point_count) * _POS(word_bits) * SUBSET_PRODS_OPEN(h));
}
