# Version 1.1 clarification before scientific evaluation

At 12:16 UTC on 1 January 2027 the PI and independent reviewer identified an error in the wording of the original registered control after the engineering fixture and before any production run. This note accompanies the immutable version 1 protocol and supersedes the first sentence describing the shuffle operation. The intervention has always been the archived independently shuffled pair-count encoding evaluated with the intact pair-count settings.

For each observation–action column of the unprojected count table, independently permute its entries across windows. This preserves that column's histogram and Euclidean norm before projection, while disrupting its correspondence with the other columns on a given window. This operation does not permute the keys and need not preserve projected vector lengths. The Gaussian direction control separately preserves the length of each projected feature vector.

The runner, source manifest, comparison arms, sample, endpoints, decision rules, budget and planned contrasts remain unchanged. The source of truth for both encodings is sol/archived/prototype_transfer.py, function encode_layout. Reproduction requires the original protocol and this clarification together.
