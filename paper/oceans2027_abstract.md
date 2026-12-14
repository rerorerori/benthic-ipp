# OCEANS 2027 Aberdeen — abstract draft

> Updated 2026-12-14 with final M5b and M5c numbers.
> Aberdeen 2027 (aberdeen27.oceansconference.org): abstract deadline 15 January 2027, notifications March 2027,
> final paper 24 May 2027. Length and format rules are only in the submission portal (login). The previous edition
> (Monterey 2026) asked for 500–1,000 words, at most two pages including references, PDF, US Letter, with the
> principal author, affiliation and title at the top; full papers were 4–6 pages plus references (references not counted).
> The main version below is about 560 words. Check the portal before submitting.

**Title:** Does Calibration Matter for Informative Path Planning? A Controlled Study of In-Mission Benthic Substrate Mapping

**Authors:** Emre Aydemir, [co-authors / affiliation]

**Topic area:** Autonomous underwater vehicles; Ocean observing and mapping; Machine learning for ocean science

## Abstract

Autonomous underwater vehicles (AUVs) are increasingly asked to decide during a mission where to collect imagery, using the uncertainty of a habitat map built from acoustic data. Such informative path planning (IPP) can only be as good as the uncertainty it is given, yet prior comparisons change the uncertainty method together with the model, which confounds calibration with model class. We study calibration as a controlled variable on real data.

Using multibeam bathymetry and backscatter from the USGS California State Waters Mapping Program, we simulate camera-equipped AUV missions in 1 km × 1 km windows in which a three-class substrate model (sparse variational Gaussian process; deep-ensemble and evidential variants) is learned from scratch from the cells observed along the track and refit every 500 m. We compare greedy entropy and BALD planners, a path-cost entropy planner and a map-wide variance-reduction planner inspired by integrated Bernoulli variance against a budget-matched lawnmower, using pre-registered paired tests over 20 windows in two regions (more than 4,000 simulated missions in total).

Greedy entropy and BALD planners were worse than budget-matched coverage in every region and budget (median increase in map negative log-likelihood 0.09–0.27 nats; significant in 9 of 12 tests): they stayed near boundaries they had already found and covered only about 30% of the window extent after 4 km, against 100% for the lawnmower. A path-cost entropy planner that moves to distant uncertain blocks beat the lawnmower at 4 and 5.5 km in all ten windows of one region (median −0.03 nats) and matched it at 8 km. Holding the model fixed, we then make its planning uncertainty over- or under-confident by temperature scaling and recalibrate it in mission from the vehicle's own observations, separating the effect of calibration on which data are collected from its effect on the reported map. In 3,120 further pre-registered missions, neither intervention changed a conclusion: none of 36 primary contrasts was significant after correction, the path-cost planner's maps changed by at most 0.011 nats, and a temperature change redirected greedy planners about as much as a different random seed. Even an oracle temperature fitted on the true labels did not improve the data the greedy planners collected. In-mission recalibration from cells chosen by greedy planners tended towards overconfidence, whereas coverage data gave a nearly unbiased temperature. A planner that scores each candidate by the expected reduction of map-wide Bernoulli variance, a multi-class variant of integrated Bernoulli variance derived for the sparse GP, reduced map-wide variance more than a per-cell criterion yet was worse than the lawnmower in all 20 windows at every budget; a corrected version with cross-class terms did not differ from it. A rollout planner that looks 900 m ahead was practically equivalent to the path-cost planner, which already covered most of the window. A planner that spreads over pre-mission clusters of the acoustic features, without consulting the model, did as well as the path-cost planner and beat the lawnmower at 5.5 km. Replacing the hand-crafted terrain and backscatter features with features from a convolutional autoencoder made the maps clearly worse (+0.21 to +0.28 nats), also in the region the encoder had never seen, and combining both did not help, but the ranking of the planners stayed the same. Uniform label noise of 10–20% raised map error by 0.08–0.19 nats but did not change the ranking, and an evidential classifier was clearly worse than the GP, with an uncertainty that barely shrank after the first kilometre. For this task, spatial spread, not the choice or calibration of the uncertainty measure, decided the outcome.

Finally, the reference map used for scoring was derived from the same acoustic inputs and agreed with independent towed-video observations at only 55–75% (three classes, exact cell; 79–89% within 10 m), and an in-mission model could agree with video as well as the reference did. We therefore report map-based and video-based scores separately and argue that adaptive benthic surveys need both calibrated uncertainty and independent validation. Code and pre-registration documents are openly available.

## Short version (~150 words)

AUVs that choose where to image during a mission rely on the uncertainty of a habitat map built from acoustic data. We isolate the role of that uncertainty's calibration. On USGS multibeam bathymetry and backscatter, simulated AUV missions learn a three-class substrate model from scratch along the track. Across 840 pre-registered missions, greedy entropy and BALD planners lost to a budget-matched lawnmower because they stayed near already-found boundaries, while a path-cost entropy planner beat it at low budgets. Temperature-controlled over- and under-confidence and in-mission recalibration then separate how calibration affects data collection from how it affects the reported map; neither changed a conclusion, and recalibration from greedily chosen cells tended towards overconfidence. A map-wide integrated-variance planner also lost to coverage in every window. The acoustic reference map agreed with independent video at only 55–75%, so we report both map- and video-based scores.

## Notes for the author
- M5b numbers: final data, independently audited 2026-12-14 (paper/data/m5b_audit_final.txt, m5b_secondary_audit.py).
- M5c numbers: paper/data/m5c (m5c_analysis.py). Mission count: M5 840 + M5b 3,120 + M5c 180 (+ pilots).
- M6 (rollout) added 2026-12-14 from final, independently recomputed data (paper/data/m6).
- M7 (feature coverage) and M8 (learned features) added 2026-12-14 from final, independently recomputed data (paper/data/m7, paper/data/m8).
- Numbers above are from the independently re-computed M5 statistics (paper Table I) and the reference-map analysis (paper Table II).
- "All ten windows of one region" = Half Moon Bay; Bodega Head pointed the same way (7/10) but was not significant — keep this honest wording.
- Do not claim the in-mission model is "more accurate than the reference": the video sample is small (69–102 points) and the result reverses in Bodega Head.
