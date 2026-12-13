# refs.bib verification (2026-12-13)

Sources: Crossref REST API (`api.crossref.org/works/<DOI>` and `?query.bibliographic=`), arXiv API (`export.arxiv.org/api/query`), USGS Pubs Warehouse API and index pages, GitHub API/README. refs.bib was not edited.

Status meanings: CONFIRMED = existing fields correct (missing fields may be suggested); CORRECTED = at least one existing field wrong or placeholder; NOT FOUND = no authoritative record.

---

### shields2023feature: CONFIRMED (add volume/pages/DOI)
- Authors: Jackson Shields, Oscar Pizarro, Stefan B. Williams
- Title: Feature Space Exploration for Planning Initial Benthic AUV Surveys
- Field Robotics, vol. 3, pp. 652--686, 2023 (Apr.), DOI 10.55417/fr.2023021
- Source: https://api.crossref.org/works/10.55417/fr.2023021

```bibtex
@article{shields2023feature,
  author  = {Shields, Jackson and Pizarro, Oscar and Williams, Stefan B.},
  title   = {Feature Space Exploration for Planning Initial Benthic {AUV} Surveys},
  journal = {Field Robotics},
  volume  = {3},
  pages   = {652--686},
  year    = {2023},
  doi     = {10.55417/fr.2023021}
}
```

### rigby2010toward: CONFIRMED (add pages)
- Authors: Paul Rigby, Oscar Pizarro, Stefan B. Williams
- J. Field Robotics 27(6):741--758, 2010, DOI 10.1002/rob.20372
- Source: https://api.crossref.org/works/10.1002/rob.20372
- Add `pages = {741--758}`.

### rao2017multimodal: CONFIRMED
- Authors (5, as in bib): Dushyant Rao, Mark De Deuge, Navid Nourani-Vatani, Stefan B. Williams, Oscar Pizarro
- IJRR 36(1):24--43, 2017 (online 14 Dec 2016), DOI 10.1177/0278364916679892
- Source: https://api.crossref.org/works/10.1177/0278364916679892

### anyosa2023adaptive: CONFIRMED (add DOI)
- Authors: Susan Anyosa, Jo Eidsvik, Oscar Pizarro (first names correct)
- Title (Crossref): "Adaptive spatial designs minimizing the integrated Bernoulli variance in spatial logistic regression models - with an application to benthic habitat mapping". The bib's dash form is fine.
- Computational Statistics & Data Analysis 179:107643, March 2023, DOI 10.1016/j.csda.2022.107643
- Source: https://api.crossref.org/works?query.bibliographic=Anyosa+Eidsvik+Pizarro+adaptive+spatial+designs

### liang2025selfsupervised: CORRECTED
- Authors: Cailei Liang, Jose Cappelletto, Miquel Massot-Campos, Adrian Bodenmann, Veerle A. I. Huvenne, Catherine Wardell, Brian J. Bett, Darryl Newborough, Blair Thornton
- IJRR 44(14):2340--2364, 2025 (online 27 May 2025), DOI 10.1177/02783649251343640
- Source: https://api.crossref.org/works/10.1177/02783649251343640

```bibtex
@article{liang2025selfsupervised,
  author  = {Liang, Cailei and Cappelletto, Jose and Massot-Campos, Miquel and Bodenmann, Adrian and Huvenne, Veerle A. I. and Wardell, Catherine and Bett, Brian J. and Newborough, Darryl and Thornton, Blair},
  title   = {Self-Supervised Learning with Multimodal Remote Sensed Maps for Seafloor Visual Class Inference},
  journal = {Int. J. Robotics Research},
  volume  = {44},
  number  = {14},
  pages   = {2340--2364},
  year    = {2025},
  doi     = {10.1177/02783649251343640}
}
```

### yamada2022geoclr: CONFIRMED (add volume/pages/DOI)
- Authors: Takaki Yamada, Adam Prügel-Bennett, Stefan B. Williams, Oscar Pizarro, Blair Thornton
- Field Robotics, vol. 2, pp. 1134--1155, 2022 (June), DOI 10.55417/fr.2022037
- Source: Crossref query (DOI 10.55417/fr.2022037)

```bibtex
@article{yamada2022geoclr,
  author  = {Yamada, Takaki and Pr{\"u}gel-Bennett, Adam and Williams, Stefan B. and Pizarro, Oscar and Thornton, Blair},
  title   = {{GeoCLR}: Georeference Contrastive Learning for Efficient Seafloor Image Interpretation},
  journal = {Field Robotics},
  volume  = {2},
  pages   = {1134--1155},
  year    = {2022},
  doi     = {10.55417/fr.2022037}
}
```

### casadoperez2026better: CORRECTED (author order: Popović is 2nd, not last)
- Authors (arXiv order): Alejandro Casado-Pérez, Marija Popović, Daniel Gutiérrez-Reina, Sergio L. Toral, Samuel Yanes
- Title matches. arXiv:2611.21783 (v1 16 Nov 2026, v2 26 Nov 2026). Comment: "Submitted to IEEE Transactions on Robotics".
- Source: https://export.arxiv.org/api/query?id_list=2611.21783 (abs: https://arxiv.org/abs/2611.21783)

```bibtex
@misc{casadoperez2026better,
  author       = {Casado-P{\'e}rez, Alejandro and Popovi{\'c}, Marija and Guti{\'e}rrez-Reina, Daniel and Toral, Sergio L. and Yanes, Samuel},
  title        = {Better Calibrated, Better Planned: Uncertainty-Aware Multi-{ASV} Informative Path Planning for Oil Spill Monitoring},
  year         = {2026},
  howpublished = {arXiv:2611.21783},
  note         = {Submitted to IEEE Trans. Robotics}
}
```

### ruckin2023informative: CONFIRMED (add pages/DOI)
- Authors: Julius Rückin, Federico Magistri, Cyrill Stachniss, Marija Popović
- IEEE Trans. Robotics 39(6):4279--4296, Dec. 2023, DOI 10.1109/TRO.2023.3313811
- Source: Crossref query (DOI 10.1109/tro.2023.3313811)
- Add `pages = {4279--4296}`, `doi = {10.1109/TRO.2023.3313811}`.

### jurgens2024epistemic: CORRECTED
- Authors: Mira Jürgens, Nis Meinert, Viktor Bengs, Eyke Hüllermeier, Willem Waegeman
- Title matches. ICML 2024 (Proc. 41st ICML, PMLR vol. 235), pp. 22624--22642 (arXiv journal_ref)
- Source: https://export.arxiv.org/api/query?id_list=2402.09056

```bibtex
@inproceedings{jurgens2024epistemic,
  author    = {J{\"u}rgens, Mira and Meinert, Nis and Bengs, Viktor and H{\"u}llermeier, Eyke and Waegeman, Willem},
  title     = {Is Epistemic Uncertainty Faithfully Represented by Evidential Deep Learning Methods?},
  booktitle = {Proc. Int. Conf. Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {235},
  pages     = {22624--22642},
  year      = {2024},
  note      = {arXiv:2402.09056}
}
```

### shen2024mirage: CORRECTED
- Authors: Maohao Shen, J. Jon Ryu, Soumya Ghosh, Yuheng Bu, Prasanna Sattigeri, Subhro Das, Gregory W. Wornell
- Title matches. NeurIPS 37 (2024), pp. 107830--107864, DOI 10.52202/079017-3424; arXiv:2402.06160
- Sources: Crossref query (DOI 10.52202/079017-3424); https://export.arxiv.org/api/query?search_query=ti:... (arXiv 2402.06160)

```bibtex
@inproceedings{shen2024mirage,
  author    = {Shen, Maohao and Ryu, J. Jon and Ghosh, Soumya and Bu, Yuheng and Sattigeri, Prasanna and Das, Subhro and Wornell, Gregory W.},
  title     = {Are Uncertainty Quantification Capabilities of Evidential Deep Learning a Mirage?},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {37},
  pages     = {107830--107864},
  year      = {2024},
  doi       = {10.52202/079017-3424}
}
```

### radoux2020reference: CORRECTED (title)
- Authors: Julien Radoux, Patrick Bogaert
- Title: About the Pitfall of Erroneous Validation Data in the Estimation of Confusion Matrices
- Remote Sensing 12(24):4128, 2020, DOI 10.3390/rs12244128
- Source: Crossref query (DOI 10.3390/rs12244128)

```bibtex
@article{radoux2020reference,
  author  = {Radoux, Julien and Bogaert, Patrick},
  title   = {About the Pitfall of Erroneous Validation Data in the Estimation of Confusion Matrices},
  journal = {Remote Sensing},
  volume  = {12},
  number  = {24},
  pages   = {4128},
  year    = {2020},
  doi     = {10.3390/rs12244128}
}
```

### foody2010assessing: CONFIRMED (add number/pages/DOI)
- Author: Giles M. Foody
- Remote Sensing of Environment 114(10):2271--2285, Oct. 2010, DOI 10.1016/j.rse.2010.05.003
- Source: Crossref query
- Add `number = {10}`, `pages = {2271--2285}`, `doi = {10.1016/j.rse.2010.05.003}`.

### roberts2017cross: CORRECTED (full author list)
- Authors (14): David R. Roberts, Volker Bahn, Simone Ciuti, Mark S. Boyce, Jane Elith, Gurutzeta Guillera-Arroita, Severin Hauenstein, José J. Lahoz-Monfort, Boris Schröder, Wilfried Thuiller, David I. Warton, Brendan A. Wintle, Florian Hartig, Carsten F. Dormann
- Ecography 40(8):913--929, 2017, DOI 10.1111/ecog.02881
- Source: Crossref query (DOI 10.1111/ecog.02881)

```bibtex
@article{roberts2017cross,
  author  = {Roberts, David R. and Bahn, Volker and Ciuti, Simone and Boyce, Mark S. and Elith, Jane and Guillera-Arroita, Gurutzeta and Hauenstein, Severin and Lahoz-Monfort, Jos{\'e} J. and Schr{\"o}der, Boris and Thuiller, Wilfried and Warton, David I. and Wintle, Brendan A. and Hartig, Florian and Dormann, Carsten F.},
  title   = {Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure},
  journal = {Ecography},
  volume  = {40},
  number  = {8},
  pages   = {913--929},
  year    = {2017},
  doi     = {10.1111/ecog.02881}
}
```

### misiuk2024benthic: CONFIRMED (add DOI)
- Authors: Benjamin Misiuk, Craig J. Brown. Title matches exactly.
- Estuarine, Coastal and Shelf Science 296:108599, Jan. 2024, DOI 10.1016/j.ecss.2023.108599 (a preprint exists at DOI 10.31223/X5DD4S)
- Source: Crossref query

### usgs_ds781: CORRECTED
- Compilers: Nadine E. Golden, Guy R. Cochrane. Year 2013.
- USGS suggested citation: "Golden, N.E. and Cochrane, G.R., compilers, 2013, California State Waters Map Series Data Catalog: U.S. Geological Survey Data Series 781, https://doi.org/10.3133/ds781."
- Sources: https://pubs.usgs.gov/ds/781/ ; https://pubs.usgs.gov/pubs-services/publication/?indexId=ds781 ; https://api.crossref.org/works/10.3133/ds781

```bibtex
@misc{usgs_ds781,
  author       = {Golden, Nadine E. and Cochrane, Guy R.},
  title        = {California State Waters Map Series Data Catalog},
  howpublished = {U.S. Geological Survey Data Series 781 (compilers)},
  year         = {2013},
  doi          = {10.3133/ds781}
}
```

### cochrane2008video: CORRECTED (book chapter located)
- Author: Guy R. Cochrane (USGS, Santa Cruz)
- Title: Video-Supervised Classification of Sonar Data for Mapping Seafloor Habitat
- In: J. R. Reynolds and H. G. Greene (eds.), *Marine Habitat Mapping Technology for Alaska*, Alaska Sea Grant College Program, University of Alaska Fairbanks, 2008, pp. 185--194 (Chapter 13). DOI 10.4027/mhmta.2008.13
- Abstract describes a raster "seafloor character map" made by video-groundtruthed supervised classification of sonar derivatives, published in folios with the sonar/video data. This matches the product used in the California State Waters maps. I could not open the full text (archive copies returned 403/502), so the specific inputs (rugosity, backscatter) were not checked against the chapter text.
- Sources: https://api.crossref.org/works/10.4027/mhmta.2008.13 ; editors from Crossref record of the book, DOI 10.4027/mhmta.2008

```bibtex
@incollection{cochrane2008video,
  author    = {Cochrane, Guy R.},
  title     = {Video-Supervised Classification of Sonar Data for Mapping Seafloor Habitat},
  booktitle = {Marine Habitat Mapping Technology for {A}laska},
  editor    = {Reynolds, J. R. and Greene, H. G.},
  publisher = {Alaska Sea Grant College Program, University of Alaska Fairbanks},
  address   = {Fairbanks, AK},
  pages     = {185--194},
  year      = {2008},
  doi       = {10.4027/mhmta.2008.13}
}
```

### bathymatch2026: NOT FOUND (as a published paper)
- Repository (created 2026-12-09) gives the full title "BathyMatch: Bathymetry-Guided Semi-Supervised Seabed Substrate Mapping and Uncertainty Calibration From Multibeam Backscatter" and claims IEEE TGRS. Its own BibTeX lists only the placeholder author "Zhao, Chang and Coauthors", with no volume, pages or DOI.
- Crossref title/bibliographic search and web search found no TGRS record (Semantic Scholar was rate-limited). The paper is probably accepted or in press and not yet indexed. Do not cite volume/pages. At most, cite the repo with the corrected title and first author "Chang Zhao".
- Sources: https://api.github.com/repos/zhaochang22/BathyMatch ; https://raw.githubusercontent.com/zhaochang22/BathyMatch/main/README.md

```bibtex
@misc{bathymatch2026,
  author       = {Zhao, Chang and others},
  title        = {{BathyMatch}: Bathymetry-Guided Semi-Supervised Seabed Substrate Mapping and Uncertainty Calibration From Multibeam Backscatter},
  year         = {2026},
  howpublished = {\url{https://github.com/zhaochang22/BathyMatch}},
  note         = {Code repository; associated IEEE TGRS paper not yet indexed (checked 2026-12-13)}
}
```

### lundblad2006bpi ("others" in author list): CORRECTED (full author list)
- Authors: Emily R. Lundblad, Dawn J. Wright, Joyce Miller, Emily M. Larkin, Ronald Rinehart, David F. Naar, Brian T. Donahue, S. Miles Anderson, Tim Battista
- Marine Geodesy 29(2):89--111, 2006, DOI 10.1080/01490410600738021
- Source: Crossref query

```bibtex
@article{lundblad2006bpi,
  author  = {Lundblad, Emily R. and Wright, Dawn J. and Miller, Joyce and Larkin, Emily M. and Rinehart, Ronald and Naar, David F. and Donahue, Brian T. and Anderson, S. Miles and Battista, Tim},
  title   = {A Benthic Terrain Classification Scheme for {A}merican {S}amoa},
  journal = {Marine Geodesy},
  volume  = {29},
  number  = {2},
  pages   = {89--111},
  year    = {2006},
  doi     = {10.1080/01490410600738021}
}
```

---

## California State Waters Map Series block reports

**Offshore of Half Moon Bay**: USGS Open-File Report 2014-1214 (not a SIM). USGS suggested citation (from https://pubs.usgs.gov/of/2014/1214/):
Cochrane, G.R., Dartnell, P., Greene, H.G., Johnson, S.Y., Golden, N.E., Hartwell, S.R., Dieter, B.E., Manson, M.W., Sliter, R.W., Ross, S.L., Watt, J.T., Endris, C.A., Kvitek, R.G., Phillips, E.L., Erdey, M.D., Chin, J.L., and Bretz, C.K. (G.R. Cochrane and S.A. Cochran, eds.), 2014, California State Waters Map Series—Offshore of Half Moon Bay, California: U.S. Geological Survey Open-File Report 2014–1214, pamphlet 37 p., 10 sheets, scale 1:24,000, https://dx.doi.org/10.3133/ofr20141214.

```bibtex
@techreport{cochrane2014halfmoonbay,
  author      = {Cochrane, Guy R. and Dartnell, Peter and Greene, H. Gary and Johnson, Samuel Y. and Golden, Nadine E. and Hartwell, Stephen R. and Dieter, Bryan E. and Manson, Michael W. and Sliter, Ray W. and Ross, Stephanie L. and Watt, Janet T. and Endris, Charles A. and Kvitek, Rikk G. and Phillips, Eleyne L. and Erdey, Mercedes D. and Chin, John L. and Bretz, Carrie K.},
  editor      = {Cochrane, Guy R. and Cochran, Susan A.},
  title       = {California State Waters Map Series---Offshore of {H}alf {M}oon {B}ay, {C}alifornia},
  institution = {U.S. Geological Survey},
  type        = {Open-File Report},
  number      = {2014--1214},
  year        = {2014},
  note        = {Pamphlet 37 p., 10 sheets, scale 1:24,000},
  doi         = {10.3133/ofr20141214}
}
```

**Offshore of Bodega Head**: USGS Open-File Report 2015-1140 (not a SIM). Editors are S.Y. Johnson and S.A. Cochran (Pubs Warehouse API). The directory listing shows 10 sheets. Authors per the Pubs Warehouse API and Crossref: Samuel Y. Johnson, Peter Dartnell, Nadine E. Golden, Stephen R. Hartwell, Mercedes D. Erdey, H. Gary Greene, Guy R. Cochrane, Rikk G. Kvitek, Michael W. Manson, Charles A. Endris, Bryan E. Dieter, Janet T. Watt, Lisa M. Krigsman, Ray W. Sliter, Erik N. Lowe, John L. Chin. The pamphlet length (39 p.) and scale 1:24,000 come from a search-engine summary of the sheet citation text. I could not open the official page (pubs.usgs.gov/publication/ofr20151140 returned 403), so confirm 39 p. against the pamphlet before use.
Sources: https://pubs.usgs.gov/pubs-services/publication/?indexId=ofr20151140 ; https://api.crossref.org/works/10.3133/ofr20151140 ; https://pubs.usgs.gov/of/2015/1140/

```bibtex
@techreport{johnson2015bodegahead,
  author      = {Johnson, Samuel Y. and Dartnell, Peter and Golden, Nadine E. and Hartwell, Stephen R. and Erdey, Mercedes D. and Greene, H. Gary and Cochrane, Guy R. and Kvitek, Rikk G. and Manson, Michael W. and Endris, Charles A. and Dieter, Bryan E. and Watt, Janet T. and Krigsman, Lisa M. and Sliter, Ray W. and Lowe, Erik N. and Chin, John L.},
  editor      = {Johnson, Samuel Y. and Cochran, Susan A.},
  title       = {California State Waters Map Series---Offshore of {B}odega {H}ead, {C}alifornia},
  institution = {U.S. Geological Survey},
  type        = {Open-File Report},
  number      = {2015--1140},
  year        = {2015},
  note        = {Pamphlet 39 p. (verify), 10 sheets, scale 1:24,000},
  doi         = {10.3133/ofr20151140}
}
```

---

## Summary
18 bib entries checked (all VERIFY entries, plus lundblad2006bpi for its "others" author list), and the 2 block OFRs.
- CONFIRMED (8): shields2023feature, rigby2010toward, rao2017multimodal, anyosa2023adaptive, yamada2022geoclr, ruckin2023informative, foody2010assessing, misiuk2024benthic. All existing fields are correct; most should get the volume, pages and DOI listed above.
- CORRECTED (9): liang2025selfsupervised, casadoperez2026better (author order), jurgens2024epistemic, shen2024mirage, radoux2020reference (title), roberts2017cross, usgs_ds781, cochrane2008video, lundblad2006bpi.
- NOT FOUND (1): bathymatch2026. No indexed TGRS publication; the repo gives the full title and first author Chang Zhao only.
- Block reports: Half Moon Bay = OFR 2014-1214 (fully confirmed); Bodega Head = OFR 2015-1140 (the 39 p. pamphlet count still needs checking).

## Added 2026-12-13 (Crossref / arXiv checked)
| key | source | status |
|---|---|---|
| shields2026planning | Crossref 10.1109/JOE.2026.3701282, JOE 51(4):2600–2609 | metadata verified; full text NOT read |
| ge2023adaptive | Crossref 10.1109/JOE.2023.3252641, JOE 48(3):626–639 | metadata verified (water-mass classification, not seabed) |
| mercado2025adaptive | Crossref 10.1109/UT61067.2025.10947450 | metadata verified; abstract not available |
| todd2026hierarchical | Crossref 10.1109/ICRA57385.2026.11697237 | metadata verified; abstract not available |
| chen2026autonomous | arXiv 2603.10174 abstract page | verified as arXiv; ICRA 2026 acceptance not verified |
| anyosa2023adaptive | Crossref: CSDA 179 (Mar 2023), online 2022 | year 2023 confirmed |
