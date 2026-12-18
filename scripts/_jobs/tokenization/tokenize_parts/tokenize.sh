#!/bin/bash
sh tokenize_raw_text.sh $1 $2
sh tokenize_rnd_id_text.sh $1 $2
# sh tokenize_smolLM2_random_mask_part.sh $1 $2
sh tokenize_smolLM2_mask_rnd_id_part.sh $1 $2
