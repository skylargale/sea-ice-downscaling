"""
Result folders (under results/) of the paper's final model, for the evaluation scripts and figure builders.

The final model: one EngressNet per dataset trained on 1825 random days from 2000-2020 (seed 0), a deterministic U-Net
(det-MSE) trained on the same days, and a 10-model seed ensemble of that U-Net. Its name is "final2"; output files carry a
"_final2" suffix.

Usage in a script:  from final_set import FS   ->  FS["MESA"]["eng"], FS["MESA"]["windows"], FS["piomas2010"], ...
"""
import os

SETS = {
    "final2": {
        "MESA": {"eng": "FINAL2_MESA_random1825", "det": "FINAL2_MESA_detmse_random1825", "windows": ["2000-2020"],
                 "seedens": ["FINAL2_MESA_detmse_random1825", "FINAL2_MESA_detmse_seedens"]},
        "FOSI": {"eng": "FINAL2_FOSI_random1825", "det": "FINAL2_FOSI_detmse_random1825", "windows": ["2000-2020"],
                 "seedens": ["FINAL2_FOSI_detmse_random1825", "FINAL2_FOSI_detmse_seedens"]},
        "map_window": "2000-2020",
        "piomas2010": "PIOMAS_2010-2023_cdrv6_FINAL2_FOSI", "piomas_window": "2000-2020",
        "cells_eng": "final2_piomas", "cells_det": "final2_detmse_piomas",
        "label": "one model trained on 1825 random days from 2000-2020, seed 0",
    },
}
NAME = os.environ.get("FINAL_SET", "final2")
FS = SETS[NAME]
# MESACLIP is named "MESA" in batch names; tables use "MESACLIP"
DS_NAMES = {"MESACLIP": "MESA", "FOSI": "FOSI"}
