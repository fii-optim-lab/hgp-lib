# hgp-lib performance report

## Summary

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="2">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">128.38 s</td>
      <td align="right">-</td>
      <td align="right">235.51 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">113.08 s</td>
      <td align="right">-10.4% faster</td>
      <td align="right">206.42 s</td>
      <td align="right">-7.8% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">120.77 s</td>
      <td align="right">+11.7% slower</td>
      <td align="right">225.95 s</td>
      <td align="right">+11.5% slower</td>
    </tr>
  </tbody>
</table>

Time is the total of all scenarios measured for that version. vs previous is the geometric mean of the per-scenario time ratios, using only scenarios measured in both that version and the machine's previous available version. Named result variants are excluded.

## evaluation_default_100_literals_1_000_samples

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="2">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.3</td>
      <td align="right">24.50 ms</td>
      <td align="right">-</td>
      <td align="right">58.32 ms</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">24.36 ms</td>
      <td align="right">-0.6% faster</td>
      <td align="right">63.40 ms</td>
      <td align="right">+8.7% slower</td>
    </tr>
  </tbody>
</table>

## evaluation_default_100_literals_10_000_samples

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="2">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.3</td>
      <td align="right">33.25 ms</td>
      <td align="right">-</td>
      <td align="right">65.94 ms</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">33.49 ms</td>
      <td align="right">+0.7% slower</td>
      <td align="right">71.58 ms</td>
      <td align="right">+8.5% slower</td>
    </tr>
  </tbody>
</table>

## evaluation_default_1_000_literals_1_000_samples

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="2">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.3</td>
      <td align="right">251.40 ms</td>
      <td align="right">-</td>
      <td align="right">471.28 ms</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">251.14 ms</td>
      <td align="right">-0.1% faster</td>
      <td align="right">503.56 ms</td>
      <td align="right">+6.9% slower</td>
    </tr>
  </tbody>
</table>

## evaluation_default_1_000_literals_10_000_samples

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="2">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.3</td>
      <td align="right">350.30 ms</td>
      <td align="right">-</td>
      <td align="right">674.95 ms</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">347.41 ms</td>
      <td align="right">-0.8% faster</td>
      <td align="right">727.15 ms</td>
      <td align="right">+7.7% slower</td>
    </tr>
  </tbody>
</table>

## full_run.banknote_authentication.500_epochs

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">20.23 s</td>
      <td align="right">-</td>
      <td align="right">0.9650 +/- 0.0069</td>
      <td align="right">34.17 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">19.76 s</td>
      <td align="right">-2.3% faster</td>
      <td align="right">0.9650 +/- 0.0069</td>
      <td align="right">35.68 s</td>
      <td align="right">+4.4% slower</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">19.97 s</td>
      <td align="right">+1.1% slower</td>
      <td align="right">0.9650 +/- 0.0069</td>
      <td align="right">36.01 s</td>
      <td align="right">+0.9% slower</td>
    </tr>
  </tbody>
</table>

## full_run.breast_cancer.500_epochs

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">19.27 s</td>
      <td align="right">-</td>
      <td align="right">0.9217 +/- 0.0211</td>
      <td align="right">33.28 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">17.84 s</td>
      <td align="right">-7.5% faster</td>
      <td align="right">0.9217 +/- 0.0211</td>
      <td align="right">32.20 s</td>
      <td align="right">-3.3% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">17.75 s</td>
      <td align="right">-0.5% faster</td>
      <td align="right">0.9186 +/- 0.0193</td>
      <td align="right">32.54 s</td>
      <td align="right">+1.1% slower</td>
    </tr>
  </tbody>
</table>

## full_run.diabetes.500_epochs

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">23.21 s</td>
      <td align="right">-</td>
      <td align="right">0.6203 +/- 0.0543</td>
      <td align="right">39.52 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">22.03 s</td>
      <td align="right">-5.1% faster</td>
      <td align="right">0.6203 +/- 0.0543</td>
      <td align="right">39.46 s</td>
      <td align="right">-0.1% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">22.15 s</td>
      <td align="right">+0.5% slower</td>
      <td align="right">0.6203 +/- 0.0543</td>
      <td align="right">39.94 s</td>
      <td align="right">+1.2% slower</td>
    </tr>
  </tbody>
</table>

## full_run.ionosphere.500_epochs

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">17.51 s</td>
      <td align="right">-</td>
      <td align="right">0.9421 +/- 0.0172</td>
      <td align="right">30.53 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">16.87 s</td>
      <td align="right">-3.6% faster</td>
      <td align="right">0.9421 +/- 0.0172</td>
      <td align="right">30.13 s</td>
      <td align="right">-1.3% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">16.79 s</td>
      <td align="right">-0.5% faster</td>
      <td align="right">0.9421 +/- 0.0172</td>
      <td align="right">30.40 s</td>
      <td align="right">+0.9% slower</td>
    </tr>
  </tbody>
</table>

## full_run.spambase.500_epochs

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">36.64 s</td>
      <td align="right">-</td>
      <td align="right">0.8743 +/- 0.0161</td>
      <td align="right">73.80 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">25.11 s</td>
      <td align="right">-31.5% faster</td>
      <td align="right">0.8743 +/- 0.0161</td>
      <td align="right">44.31 s</td>
      <td align="right">-40.0% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">25.22 s</td>
      <td align="right">+0.5% slower</td>
      <td align="right">0.8743 +/- 0.0161</td>
      <td align="right">44.19 s</td>
      <td align="right">-0.3% faster</td>
    </tr>
  </tbody>
</table>

## rule_evaluation.banknote_authentication.100_rules

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">2.80 s</td>
      <td align="right">-</td>
      <td align="right">0.8564 +/- 0.0472</td>
      <td align="right">5.08 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">2.70 s</td>
      <td align="right">-3.7% faster</td>
      <td align="right">0.8564 +/- 0.0472</td>
      <td align="right">4.84 s</td>
      <td align="right">-4.8% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">1.76 s</td>
      <td align="right">-34.6% faster</td>
      <td align="right">0.8553 +/- 0.0326</td>
      <td align="right">3.59 s</td>
      <td align="right">-25.7% faster</td>
    </tr>
  </tbody>
</table>

## rule_evaluation.breast_cancer.100_rules

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">1.78 s</td>
      <td align="right">-</td>
      <td align="right">0.8827 +/- 0.0268</td>
      <td align="right">4.05 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">1.61 s</td>
      <td align="right">-9.2% faster</td>
      <td align="right">0.8827 +/- 0.0268</td>
      <td align="right">4.01 s</td>
      <td align="right">-1.1% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">2.60 s</td>
      <td align="right">+61.4% slower</td>
      <td align="right">0.8933 +/- 0.0231</td>
      <td align="right">6.34 s</td>
      <td align="right">+58.1% slower</td>
    </tr>
  </tbody>
</table>

## rule_evaluation.diabetes.100_rules

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">694.18 ms</td>
      <td align="right">-</td>
      <td align="right">0.5987 +/- 0.0385</td>
      <td align="right">1.38 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">593.36 ms</td>
      <td align="right">-14.5% faster</td>
      <td align="right">0.5987 +/- 0.0385</td>
      <td align="right">1.25 s</td>
      <td align="right">-9.6% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">1.25 s</td>
      <td align="right">+110.2% slower</td>
      <td align="right">0.5869 +/- 0.0182</td>
      <td align="right">2.62 s</td>
      <td align="right">+109.5% slower</td>
    </tr>
  </tbody>
</table>

## rule_evaluation.ionosphere.100_rules

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">534.33 ms</td>
      <td align="right">-</td>
      <td align="right">0.8799 +/- 0.0338</td>
      <td align="right">1.12 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">450.04 ms</td>
      <td align="right">-15.8% faster</td>
      <td align="right">0.8799 +/- 0.0338</td>
      <td align="right">1.02 s</td>
      <td align="right">-8.3% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">822.04 ms</td>
      <td align="right">+82.7% slower</td>
      <td align="right">0.8677 +/- 0.0321</td>
      <td align="right">1.89 s</td>
      <td align="right">+84.7% slower</td>
    </tr>
  </tbody>
</table>

## rule_evaluation.spambase.100_rules

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.2</td>
      <td align="right">5.71 s</td>
      <td align="right">-</td>
      <td align="right">0.7822 +/- 0.0186</td>
      <td align="right">12.57 s</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.3</td>
      <td align="right">5.35 s</td>
      <td align="right">-6.3% faster</td>
      <td align="right">0.7822 +/- 0.0186</td>
      <td align="right">11.92 s</td>
      <td align="right">-5.1% faster</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">11.70 s</td>
      <td align="right">+118.5% slower</td>
      <td align="right">0.7922 +/- 0.0397</td>
      <td align="right">26.80 s</td>
      <td align="right">+124.8% slower</td>
    </tr>
  </tbody>
</table>

## scoring_default_1_000

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.3</td>
      <td align="right">0.53 ms</td>
      <td align="right">-</td>
      <td align="right">0.5047 +/- 0.0204</td>
      <td align="right">1.01 ms</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">0.54 ms</td>
      <td align="right">+0.6% slower</td>
      <td align="right">0.5047 +/- 0.0204</td>
      <td align="right">0.89 ms</td>
      <td align="right">-11.7% faster</td>
    </tr>
  </tbody>
</table>

## scoring_default_10_000

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.3</td>
      <td align="right">1.19 ms</td>
      <td align="right">-</td>
      <td align="right">0.5007 +/- 0.0062</td>
      <td align="right">3.16 ms</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">1.19 ms</td>
      <td align="right">+0.4% slower</td>
      <td align="right">0.5007 +/- 0.0062</td>
      <td align="right">3.10 ms</td>
      <td align="right">-1.7% faster</td>
    </tr>
  </tbody>
</table>

## scoring_default_100_000

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.3</td>
      <td align="right">8.71 ms</td>
      <td align="right">-</td>
      <td align="right">0.5005 +/- 0.0019</td>
      <td align="right">31.11 ms</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">8.45 ms</td>
      <td align="right">-2.9% faster</td>
      <td align="right">0.5005 +/- 0.0019</td>
      <td align="right">23.23 ms</td>
      <td align="right">-25.3% faster</td>
    </tr>
  </tbody>
</table>

## scoring_default_1_000_000

<table>
  <thead>
    <tr>
      <th rowspan="2">Version</th>
      <th colspan="3">fuji-1</th>
      <th colspan="2">s2_info</th>
    </tr>
    <tr>
      <th>Time</th>
      <th>vs previous</th>
      <th>Result</th>
      <th>Time</th>
      <th>vs previous</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1.2.3</td>
      <td align="right">97.12 ms</td>
      <td align="right">-</td>
      <td align="right">0.4996 +/- 0.0006</td>
      <td align="right">290.49 ms</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td>1.2.4</td>
      <td align="right">81.72 ms</td>
      <td align="right">-15.9% faster</td>
      <td align="right">0.4996 +/- 0.0006</td>
      <td align="right">220.25 ms</td>
      <td align="right">-24.2% faster</td>
    </tr>
  </tbody>
</table>
