#!/bin/bash
sh tokenize_raw_text.sh $1 $2
sh tokenize_rnd_id_text.sh $1 $2
sh tokenize_mask_aoa_part.sh $1 $2
sh tokenize_mask_rnd_id_part.sh $1 $2
sh tokenize_low_replace_ratio_rnd_id_text.sh $1 $2
sh tokenize_low_replace_ratio_mask_aoa_part.sh $1 $2
sh tokenize_low_replace_ratio_mask_rnd_id_part.sh $1 $2
