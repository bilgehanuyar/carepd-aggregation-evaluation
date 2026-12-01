# Path patches: code/original -> code/portable

The ONLY change is mechanical: every string literal starting with the hard-coded project root
`'/content/drive/MyDrive/CARE_PD_Q1` became `__import__('os').environ['CAREPD_ROOT']+'`.
Consequence: portable scripts refuse to run unless CAREPD_ROOT is set, so they can never write into the
original project folder by accident. All other lines are byte-identical (diffs below, generated automatically).
Files without a hard-coded root are identical copies. Every portable file was byte-compiled (py_compile) successfully.

## code/portable/src/audit.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/audit.py
+++ portable/audit.py
@@ -5 +5 @@
-OUT = '/content/drive/MyDrive/CARE_PD_Q1'
+OUT = __import__('os').environ['CAREPD_ROOT']+''
```

## code/portable/src/common.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/common.py
+++ portable/common.py
@@ -5 +5 @@
-ROOT='/content/drive/MyDrive/CARE_PD_Q1'
+ROOT=__import__('os').environ['CAREPD_ROOT']+''
```

## code/portable/src/features.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/features.py
+++ portable/features.py
@@ -8 +8 @@
-RAW='/content/CARE_PD_Q1/data/raw'; OUT='/content/drive/MyDrive/CARE_PD_Q1'
+RAW='/content/CARE_PD_Q1/data/raw'; OUT=__import__('os').environ['CAREPD_ROOT']+''
```

## code/portable/src/fix_results_csv.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/fix_results_csv.py
+++ portable/fix_results_csv.py
@@ -4 +4 @@
-P='/content/drive/MyDrive/CARE_PD_Q1/results/experiment_results.csv'; shutil.copy(P, P.replace('.csv','_raw.csv'))
+P=__import__('os').environ['CAREPD_ROOT']+'/results/experiment_results.csv'; shutil.copy(P, P.replace('.csv','_raw.csv'))
```

## code/portable/src/make_notebook.py
replacements: 2; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/make_notebook.py
+++ portable/make_notebook.py
@@ -10 +10 @@
-ROOT='/content/drive/MyDrive/CARE_PD_Q1'; RAW='/content/CARE_PD_Q1/data/raw'
+ROOT=__import__('os').environ['CAREPD_ROOT']+''; RAW='/content/CARE_PD_Q1/data/raw'
@@ -50 +50 @@
-nbf.write(nb, '/content/drive/MyDrive/CARE_PD_Q1/notebooks/CARE_PD_Q1_Research.ipynb'); print('notebook written')
+nbf.write(nb, __import__('os').environ['CAREPD_ROOT']+'/notebooks/CARE_PD_Q1_Research.ipynb'); print('notebook written')
```

## code/portable/src/summarize.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/summarize.py
+++ portable/summarize.py
@@ -3 +3 @@
-ROOT='/content/drive/MyDrive/CARE_PD_Q1'; R=pd.read_csv(f'{ROOT}/results/experiment_results.csv')
+ROOT=__import__('os').environ['CAREPD_ROOT']+''; R=pd.read_csv(f'{ROOT}/results/experiment_results.csv')
```

## code/portable/src/v2/audit_checks.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/audit_checks.py
+++ portable/audit_checks.py
@@ -5 +5 @@
-sys.path.insert(0, '/content/drive/MyDrive/CARE_PD_Q1/src')
+sys.path.insert(0, __import__('os').environ['CAREPD_ROOT']+'/src')
```

## code/portable/src/v2/common_v2.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/common_v2.py
+++ portable/common_v2.py
@@ -16 +16 @@
-ROOT=os.environ.get('V2_ROOT','/content/drive/MyDrive/CARE_PD_Q1'); OUT=os.environ.get('V2_OUT', f'{ROOT}/results/validated_v2')
+ROOT=os.environ.get('V2_ROOT',__import__('os').environ['CAREPD_ROOT']+''); OUT=os.environ.get('V2_OUT', f'{ROOT}/results/validated_v2')
```

## code/portable/src/v2/make_notebook_v2.py
replacements: 2; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/make_notebook_v2.py
+++ portable/make_notebook_v2.py
@@ -13 +13 @@
-ROOT='/content/drive/MyDrive/CARE_PD_Q1'; RAW='/content/CARE_PD_Q1/data/raw'
+ROOT=__import__('os').environ['CAREPD_ROOT']+''; RAW='/content/CARE_PD_Q1/data/raw'
@@ -61 +61 @@
-nbf.write(nb, '/content/drive/MyDrive/CARE_PD_Q1/notebooks/CARE_PD_Q1_Validated.ipynb'); print('written')
+nbf.write(nb, __import__('os').environ['CAREPD_ROOT']+'/notebooks/CARE_PD_Q1_Validated.ipynb'); print('written')
```

## code/portable/src/h4/h4_agg.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/h4_agg.py
+++ portable/h4_agg.py
@@ -5 +5 @@
-sys.path.insert(0, '/content/drive/MyDrive/CARE_PD_Q1/src/v2'); sys.path.insert(0, os.path.dirname(__file__))
+sys.path.insert(0, __import__('os').environ['CAREPD_ROOT']+'/src/v2'); sys.path.insert(0, os.path.dirname(__file__))
```

## code/portable/src/h4/h4_base.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/h4_base.py
+++ portable/h4_base.py
@@ -6 +6 @@
-sys.path.insert(0, '/content/drive/MyDrive/CARE_PD_Q1/src/v2')
+sys.path.insert(0, __import__('os').environ['CAREPD_ROOT']+'/src/v2')
```

## code/portable/src/h4/h4_stats.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/h4_stats.py
+++ portable/h4_stats.py
@@ -6 +6 @@
-import sys, os, glob, json; sys.path.insert(0, '/content/drive/MyDrive/CARE_PD_Q1/src/v2')
+import sys, os, glob, json; sys.path.insert(0, __import__('os').environ['CAREPD_ROOT']+'/src/v2')
```

## code/portable/src/h4/h4_summary.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/h4_summary.py
+++ portable/h4_summary.py
@@ -3 +3 @@
-O='/content/drive/MyDrive/CARE_PD_Q1/results/h4_pilot/'; pd.set_option('display.width',250)
+O=__import__('os').environ['CAREPD_ROOT']+'/results/h4_pilot/'; pd.set_option('display.width',250)
```

## code/portable/analysis/Z1_confounder_analysis/z1_analysis.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/z1_analysis.py
+++ portable/z1_analysis.py
@@ -7 +7 @@
-R = os.environ.get('Z1_ROOT', '/content/drive/MyDrive/CARE_PD_Q1')
+R = os.environ.get('Z1_ROOT', __import__('os').environ['CAREPD_ROOT']+'')
```

## code/portable/analysis/Z1_confounder_analysis/z1_posthoc_exploratory.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/z1_posthoc_exploratory.py
+++ portable/z1_posthoc_exploratory.py
@@ -6 +6 @@
-OUT='/content/drive/MyDrive/CARE_PD_Q1/results/Z1_confounder_analysis'
+OUT=__import__('os').environ['CAREPD_ROOT']+'/results/Z1_confounder_analysis'
```

## code/portable/analysis/Z2_ceiling_analysis/z2_analysis.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/z2_analysis.py
+++ portable/z2_analysis.py
@@ -6 +6 @@
-R = os.environ.get('Z2_ROOT', '/content/drive/MyDrive/CARE_PD_Q1')
+R = os.environ.get('Z2_ROOT', __import__('os').environ['CAREPD_ROOT']+'')
```

## code/portable/analysis/Z3_replication/z3_replication.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/z3_replication.py
+++ portable/z3_replication.py
@@ -6 +6 @@
-R = os.environ.get('Z3_ROOT', '/content/drive/MyDrive/CARE_PD_Q1')
+R = os.environ.get('Z3_ROOT', __import__('os').environ['CAREPD_ROOT']+'')
```

## code/portable/analysis/Z4_synthesis/z4_unified.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/z4_unified.py
+++ portable/z4_unified.py
@@ -7 +7 @@
-R = '/content/drive/MyDrive/CARE_PD_Q1/results'; OUT = R + '/Z4_synthesis'; os.makedirs(OUT, exist_ok=False)
+R = __import__('os').environ['CAREPD_ROOT']+'/results'; OUT = R + '/Z4_synthesis'; os.makedirs(OUT, exist_ok=False)
```

## code/portable/manuscript/make_figs.py
replacements: 1; remaining hard-coded occurrences (f-strings etc., must be 0): 0

```diff
--- original/make_figs.py
+++ portable/make_figs.py
@@ -8 +8 @@
-R = '/content/drive/MyDrive/CARE_PD_Q1'
+R = __import__('os').environ['CAREPD_ROOT']+''
```

