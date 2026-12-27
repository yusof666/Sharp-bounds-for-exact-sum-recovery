# Sharp bounds for exact sum recovery from fixed-width messages on unicyclic networks

Research records for Xiaotang Yang and Junsheng Wang. This directory contains the inputs needed to identify the wireless sources, the recorded outcomes, protocol code and the values behind the paper's tables and figures. The CSV files can be read directly. None of the eight original wireless files is redistributed.

## Start with the results

| Manuscript item | Files | Interpretation |
|---|---|---|
| Table 1 | [Bounds](paper/Table_1.csv) | Analytical entries from Section 4 for a 24-cycle with a seven-edge path and a leaf. The count field has 10 bits. At 21 sum bits the two sweep bounds differ. |
| Table 2 | [By site](paper/Table_2.csv) and [by group and stride](paper/Wireless_groups.csv) | Select stride 10 on the later dates. Group numbers start at one within each site. The off-cycle columns count vertices, and the final three site columns give percentages. |
| Table 3 | [Paired means](paper/Table_3.csv) and [run times](paper/Simulation_runs.csv) | Each of 144 seeds occurs once under each schedule. Divide each completion attempt by attempts per round. The 24-round counts use both schedules. |
| Figures 1–3 | [TeX and plotted data](paper/figures/) | The schedule is a diagram. The depth curves use a closed form. The radio curves use the later-date groups. |
| 32-bit comparison | [Random-schedule results](results/ins_prime/summary.json) and [records](results/ins_prime/rows.json) | Under random, compare verify21 with prime22. Divide ticks64 by 64 and then by 144 to obtain the mean number of rounds. |

In the wireless files, n is the number of vertices, c is the cycle length, H counts scheduled attempts and T is the last declaration time. An unfinished group has T equal to H + 1. Each group at a given stride has a common attempt stream for the compared methods. The same groups recur at different strides. In Figure 3, pool the completed-group counts, but average T/H within each site before taking the unweighted mean of the four site means. At stride 10, each method uses 22,260 attempts at 32 bits per attempt. A confirmation can finish a transfer sooner even though forwarding continues.

For the simulation contrast, use the same seed for the two schedules and all methods. Average the two schedule times for each seed before taking the ratio of means. The relative reduction is one minus the Verify-4 mean divided by the comparator mean. The [stored contrasts](results/ins_words/summary.json) include one-sided lower bounds. The routine primary in experiments/ins_trial.py resamples the 144 paired instances within the six graph strata. Results for random and burst correspond to the two schedules in Table 3. The keys verify and digits correspond to Verify-4 and Digits-4.

## Source measurements

Thomas Watteyne, Constanza Pérez García and Diego Dujovne, *Mercator: Dense Wireless Connectivity Datasets for the IoT*. OpenWSN, FIT IoT-LAB, June 2017. See the [project and license](https://github.com/openwsn-berkeley/mercator/wiki#license) and the [fixed repository version](https://github.com/openwsn-berkeley/mercator_data/tree/10bf36a0d34f3e929ebab0385dc8cf1f3b72a3b0).

[Source inventory](Mercator_sources.csv) lists the earliest and latest June files at each site. Each path in [inputs.json](inputs.json) is relative to this directory. Obtain bytes 0 through 12582911 inclusive from the indicated URL and compare the SHA-256 value against the prefix. These are the first 12 MiB of each compressed file. A streaming decoder reads the first complete transaction without requiring the gzip trailer. The replay projects recorded broadcasts onto designated links. It does not measure a live deployment.

## Record layout and analysis code

The study used CPython 3.14.4 and the standard library. The recorded data can be inspected without running any experiments. Use the following function entry points in a separate working copy for further analysis.

- The 144 per-seed files in results/ins_words contain the readings, topology, schedule summaries and first declarations. The function synth(n, c, seed) in experiments/ins_trial.py generates the corresponding simulation. Use n, c and seed from each record.
- The earlier wireless files are in results/ins_radio. The matched Flat results for these dates are in results/ins_ablation under all and thin. On the later dates, results/ins_followup contains both methods together. For each group, indices c through n − 1 in runs[stride].times refer to off-cycle vertices. Count entries at most H to get the completed totals. For an individual later site, experiments.ins_followup.run_site accepts its lowercase site name and the Path to the corresponding prefix.
- The 360 later-date sensitivity settings are in results/ins_offsets. For the original setting, use the first set of link budgets in links.json and match site, group and plan in records.json. The entries record parent, child, data digits, attempts and successful deliveries. The noheader and oracle times support the alternative timing rules.
- The prime-modulus implementation is in experiments/ins_prime.py. The functions compare and summarize in experiments/ins_prime_replay.py support the comparison. Results from the regular schedules are retained in results/ins_regular.
- From paper/figures, run the following commands to rebuild the artwork with Python and a TeX Live installation containing TikZ and PGFPlots.

~~~text
python prepare_data.py ../../results/ins_followup/summary.json
pdflatex Figure_1.tex
pdflatex Figure_2.tex
pdflatex Figure_3.tex
~~~

## Scope and integrity

This selection covers the paper. The original research modules also contain entry points for other studies. Their project-wide freeze and run commands refer to files outside this selection. The simulations and wireless replays above use the individual functions. The historical design and checksum records retain their original scope. In this selection, the simulation summary omits unrelated contact results, and the earlier ablation records retain only the wireless conditions. Supporting libraries are included to preserve imports. Three descriptions in the code omit local paths or an unrelated project note. These edits leave the algorithms and records unchanged. The manifest [SHA256SUMS.txt](SHA256SUMS.txt) covers the files in this directory except itself. The checksums refer to exact bytes, including line endings.
