// kivi_packed_decode.metal
// Read as plain text by veloxquant_mlx/metal/_kivi_packed_decode.py and
// JIT-compiled by mx.fast.metal_kernel; it is not compiled on its own.
//
// Rebuilds one full [BH, S, DHEAD] K or V tensor from KIVIPackedKVCache's
// storage in a single pass: rows [0, NQ) are decoded from packed codes, rows
// [NQ, S) are copied from the fp16 tail. Writing the final layout directly
// avoids the unpack, convert, rescale, transpose and concatenate intermediates
// of the MLX path, each as large as the whole history.
//
// Code layout (LSB first, PER_WORD codes per uint32 word, W words per group):
//   KEYS   (per-channel, KEY_AXIS=1): words [BH, G, DHEAD, W],
//          group (g, d) holds tokens g*GS .. g*GS+GS-1 of channel d.
//          lo/hi [BH, G, DHEAD].
//   VALUES (per-token, KEY_AXIS=0): words [BH, NQ, NGD, W],
//          group (s, gd) holds channels gd*GS .. of token s.
//          lo/hi [BH, NQ, NGD].
//
// Grid: (DHEAD, S, BH), one thread per output element.

    const uint d  = thread_position_in_grid.x;
    const uint s  = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;

    const uint S  = tail_shape[1];
#if KEY_AXIS
    const uint G  = words_shape[1];
    const uint NQ = G * GS;
#else
    const uint NQ = words_shape[1];
#endif
    const uint n   = NQ + S;
    const uint dst = (bh * n + s) * DHEAD + d;

    if (s >= NQ) {
        out[dst] = tail[(bh * S + (s - NQ)) * DHEAD + d];
        return;
    }

#if KEY_AXIS
    const uint grp = (bh * G + s / GS) * DHEAD + d;
    const uint pos = s % GS;
#else
    const uint grp = (bh * NQ + s) * NGD + d / GS;
    const uint pos = d % GS;
#endif

    const uint word = words[grp * W + pos / PER_WORD];
    const uint code = (word >> ((pos % PER_WORD) * BITS)) & uint(LEVELS);

    const float gmin  = float(lo[grp]);
    const float gmax  = float(hi[grp]);
    const float scale = max((gmax - gmin) / float(LEVELS), float(EPS));
    // Two separately-rounded ops, not an fma, to match the MLX path bit for bit
    // (see kivi_group_quant_channel.metal).
    const float prod = float(code) * scale;
    out[dst] = T(prod + gmin);
