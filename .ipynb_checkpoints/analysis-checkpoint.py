"""
Life Expectancy Analysis — PySpark
===================================
Every analysis below targets variables with |r| ≥ 0.40 against Life Expectancy:

  Schooling                        r =  0.73  ← strongest positive driver
  Income composition of resources  r =  0.72
  Adult Mortality                  r = -0.70  ← strongest negative driver
  HIV/AIDS                         r = -0.59
  BMI                              r =  0.54
  GDP                              r =  0.44
  Alcohol                          r =  0.40

Weak predictors (|r| < 0.20) — Population, Measles, Year — are excluded from
modelling to avoid noise and multicollinearity.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    avg, count, col, desc, asc, corr, round as spark_round, stddev
)
from pyspark.ml.feature import VectorAssembler, Imputer, StandardScaler
from pyspark.ml.regression import LinearRegression, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
import pandas as pd

# ── 1. SPARK SESSION ──────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("LifeExpectancy_StrongRelationships") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
print("Spark version:", spark.version)

# ── 2. LOAD & CLEAN ───────────────────────────────────────────────────────────
raw = spark.read.csv("life_expectance.csv", header=True, inferSchema=True)

# Strip whitespace from all column names (the CSV has trailing spaces)
clean_names = {c: c.strip() for c in raw.columns}
df = raw.toDF(*[c.strip() for c in raw.columns])

print(f"\nRecords: {df.count()}  |  Columns: {len(df.columns)}")
df.printSchema()
df.createOrReplaceTempView("life_data")

# ── 3. CORRELATION AUDIT (WHY these variables?) ───────────────────────────────
# Confirm which features earn their place in the model before any analysis.
print("\n" + "="*65)
print("STEP 3 — Pearson Correlations with Life Expectancy")
print("(Only variables with |r| ≥ 0.40 are used downstream)")
print("="*65)

target = "Life expectancy"
feature_candidates = [
    "Schooling", "Income composition of resources",
    "Adult Mortality", "HIV/AIDS", "BMI",
    "GDP", "Alcohol",
    # weaker ones kept for reference, excluded from model
    "Diphtheria", "Polio", "Hepatitis B",
    "Total expenditure", "thinness  1-19 years",
]

for feat in feature_candidates:
    try:
        r = df.stat.corr(target, feat)
        flag = "  ← STRONG (|r|≥0.40)" if abs(r) >= 0.40 else ""
        print(f"  {feat:<38} r = {r:+.3f}{flag}")
    except Exception:
        pass

# ── 4. SQL ANALYSIS A — Schooling & Income vs Life Expectancy ────────────────
# WHY: Schooling (r=0.73) and Income composition (r=0.72) are the two strongest
# positive predictors.  Education raises health literacy; higher income
# composition reflects access to food, healthcare, and sanitation.
print("\n" + "="*65)
print("STEP 4A — Life Expectancy by Schooling Tier")
print("Rationale: Schooling r = +0.73 (strongest positive predictor)")
print("="*65)

spark.sql("""
    SELECT
        CASE
            WHEN Schooling < 8  THEN '1. Low (<8 yrs)'
            WHEN Schooling < 12 THEN '2. Medium (8–12 yrs)'
            WHEN Schooling < 16 THEN '3. High (12–16 yrs)'
            ELSE                     '4. Very High (>16 yrs)'
        END AS schooling_tier,
        ROUND(AVG(`Life expectancy`), 2)  AS avg_life_exp,
        ROUND(AVG(Schooling), 2)          AS avg_schooling,
        COUNT(*)                          AS records
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL AND Schooling IS NOT NULL
    GROUP BY schooling_tier
    ORDER BY schooling_tier
""").show()

print("\nSTEP 4B — Life Expectancy by Income Composition Quartile")
print("Rationale: Income composition r = +0.72")
spark.sql("""
    SELECT
        CASE
            WHEN `Income composition of resources` < 0.4  THEN '1. Very Low (<0.4)'
            WHEN `Income composition of resources` < 0.6  THEN '2. Low (0.4–0.6)'
            WHEN `Income composition of resources` < 0.8  THEN '3. Medium (0.6–0.8)'
            ELSE                                               '4. High (≥0.8)'
        END AS income_tier,
        ROUND(AVG(`Life expectancy`), 2)                        AS avg_life_exp,
        ROUND(AVG(`Income composition of resources`), 3)        AS avg_income_comp,
        COUNT(*)                                                 AS records
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL
      AND `Income composition of resources` IS NOT NULL
      AND `Income composition of resources` > 0
    GROUP BY income_tier
    ORDER BY income_tier
""").show()

# ── 5. SQL ANALYSIS B — Adult Mortality vs Life Expectancy ───────────────────
# WHY: Adult Mortality r = -0.70. Countries with high premature adult deaths
# mechanically depress average life expectancy; it's also a proxy for
# healthcare system quality and chronic-disease burden.
print("\n" + "="*65)
print("STEP 5 — Adult Mortality Burden vs Life Expectancy")
print("Rationale: Adult Mortality r = -0.70 (strongest negative predictor)")
print("="*65)

spark.sql("""
    SELECT
        CASE
            WHEN `Adult Mortality` < 50   THEN '1. Very Low (<50)'
            WHEN `Adult Mortality` < 150  THEN '2. Low (50–150)'
            WHEN `Adult Mortality` < 300  THEN '3. High (150–300)'
            ELSE                               '4. Very High (>300)'
        END AS mortality_band,
        ROUND(AVG(`Life expectancy`), 2)   AS avg_life_exp,
        ROUND(AVG(`Adult Mortality`), 1)   AS avg_adult_mortality,
        COUNT(*)                           AS records
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL AND `Adult Mortality` IS NOT NULL
    GROUP BY mortality_band
    ORDER BY mortality_band
""").show()

# ── 6. SQL ANALYSIS C — HIV/AIDS burden ──────────────────────────────────────
# WHY: HIV/AIDS r = -0.59. Sub-Saharan Africa shows how epidemic HIV
# collapsed life expectancy by 10–15 years during peak years.
print("\n" + "="*65)
print("STEP 6 — HIV/AIDS Deaths per 1000 vs Life Expectancy")
print("Rationale: HIV/AIDS r = -0.59")
print("="*65)

spark.sql("""
    SELECT
        CASE
            WHEN `HIV/AIDS` < 0.5  THEN '1. Near-zero (<0.5)'
            WHEN `HIV/AIDS` < 2    THEN '2. Low (0.5–2)'
            WHEN `HIV/AIDS` < 10   THEN '3. Medium (2–10)'
            ELSE                        '4. High (>10)'
        END AS hiv_band,
        ROUND(AVG(`Life expectancy`), 2)  AS avg_life_exp,
        ROUND(AVG(`HIV/AIDS`), 2)         AS avg_hiv_deaths,
        COUNT(*)                          AS records
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL AND `HIV/AIDS` IS NOT NULL
    GROUP BY hiv_band
    ORDER BY hiv_band
""").show()

# ── 7. SQL ANALYSIS D — Developed vs Developing: driver comparison ───────────
# WHY: Combining all strong-r predictors to show the structural gap between
# country groups, not just the outcome (life expectancy).
print("\n" + "="*65)
print("STEP 7 — Strong-Driver Comparison: Developed vs Developing")
print("="*65)

spark.sql("""
    SELECT
        Status,
        COUNT(*)                                                  AS records,
        ROUND(AVG(`Life expectancy`), 2)                          AS avg_life_exp,
        ROUND(AVG(Schooling), 2)                                  AS avg_schooling,
        ROUND(AVG(`Income composition of resources`), 3)          AS avg_income_comp,
        ROUND(AVG(`Adult Mortality`), 1)                          AS avg_adult_mortality,
        ROUND(AVG(`HIV/AIDS`), 3)                                 AS avg_hiv,
        ROUND(AVG(GDP), 0)                                        AS avg_gdp
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL AND Status IS NOT NULL
    GROUP BY Status
    ORDER BY avg_life_exp DESC
""").show()

# ── 8. SQL ANALYSIS E — Top / Bottom 10 countries (driver-aware) ─────────────
print("\n" + "="*65)
print("STEP 8 — Top 10 Countries (highest life expectancy + key drivers)")
print("="*65)

spark.sql("""
    SELECT
        Country, Status,
        ROUND(AVG(`Life expectancy`), 2)                         AS avg_life_exp,
        ROUND(AVG(Schooling), 2)                                 AS avg_schooling,
        ROUND(AVG(`Income composition of resources`), 3)         AS avg_income_comp,
        ROUND(AVG(`Adult Mortality`), 1)                         AS avg_adult_mortality
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL
    GROUP BY Country, Status
    ORDER BY avg_life_exp DESC
    LIMIT 10
""").show(truncate=False)

print("\nBottom 10 Countries (lowest life expectancy + key drivers)")
spark.sql("""
    SELECT
        Country, Status,
        ROUND(AVG(`Life expectancy`), 2)                         AS avg_life_exp,
        ROUND(AVG(Schooling), 2)                                 AS avg_schooling,
        ROUND(AVG(`Income composition of resources`), 3)         AS avg_income_comp,
        ROUND(AVG(`Adult Mortality`), 1)                         AS avg_adult_mortality,
        ROUND(AVG(`HIV/AIDS`), 2)                                AS avg_hiv
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL
    GROUP BY Country, Status
    ORDER BY avg_life_exp ASC
    LIMIT 10
""").show(truncate=False)

# ── 9. RDD — GDP percentile buckets (r = +0.44) ──────────────────────────────
# WHY: GDP is a meaningful but non-linear predictor — marginal gains plateau
# at very high GDP. RDD map/reduce makes the bucketing clear.
print("\n" + "="*65)
print("STEP 9 — RDD: Life Expectancy by GDP Tier  (GDP r = +0.44)")
print("="*65)

rdd = df.rdd.filter(
    lambda r: r["Life expectancy"] is not None and r["GDP"] is not None and r["GDP"] > 0
)

def gdp_bucket(row):
    gdp = row["GDP"]
    le  = row["Life expectancy"]
    if gdp < 1000:     key = "1. Very Low GDP (<1k)"
    elif gdp < 5000:   key = "2. Low GDP (1k–5k)"
    elif gdp < 15000:  key = "3. Medium GDP (5k–15k)"
    else:              key = "4. High GDP (>15k)"
    return (key, (le, 1))

gdp_stats = (
    rdd.map(gdp_bucket)
       .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1]))
       .mapValues(lambda v: round(v[0]/v[1], 2))
       .sortByKey()
       .collect()
)

for bucket, avg_le in gdp_stats:
    print(f"  {bucket:<28}  avg life expectancy = {avg_le}")

# ── 10. MLlib — Linear Regression (strong features only) ─────────────────────
# WHY: Using only the 7 features with |r| ≥ 0.40 prevents noise features
# (Population r=-0.02, Measles r=-0.07) from diluting the model.
print("\n" + "="*65)
print("STEP 10 — MLlib Linear Regression")
print("Features: the 7 variables with |r| ≥ 0.40 only")
print("="*65)

STRONG_FEATURES = [
    "Schooling",                       # r = +0.73
    "Income composition of resources", # r = +0.72
    "Adult Mortality",                 # r = -0.70
    "HIV/AIDS",                        # r = -0.59
    "BMI",                             # r = +0.54
    "GDP",                             # r = +0.44
    "Alcohol",                         # r = +0.40
]

imputer = Imputer(inputCols=STRONG_FEATURES, outputCols=STRONG_FEATURES)
df_imp = imputer.fit(df).transform(df)

assembler = VectorAssembler(
    inputCols=STRONG_FEATURES, outputCol="raw_features", handleInvalid="skip"
)
scaler = StandardScaler(
    inputCol="raw_features", outputCol="features",
    withMean=True, withStd=True
)

df_ml = (
    assembler.transform(df_imp)
    .select("raw_features", col("Life expectancy").alias("label"))
    .dropna()
)

pipeline = Pipeline(stages=[scaler])

# Use raw_features for LR (scaler inside pipeline)
assembler2 = VectorAssembler(
    inputCols=STRONG_FEATURES, outputCol="features", handleInvalid="skip"
)
df_ml2 = assembler2.transform(df_imp) \
    .select("features", col("Life expectancy").alias("label")) \
    .dropna()

train, test = df_ml2.randomSplit([0.8, 0.2], seed=42)

lr = LinearRegression(featuresCol="features", labelCol="label")
lr_model = lr.fit(train)
preds_lr = lr_model.transform(test)

rmse_lr = RegressionEvaluator(labelCol="label", predictionCol="prediction",
                               metricName="rmse").evaluate(preds_lr)
r2_lr   = RegressionEvaluator(labelCol="label", predictionCol="prediction",
                               metricName="r2").evaluate(preds_lr)

print(f"\n  Linear Regression (strong features only):")
print(f"    RMSE = {round(rmse_lr, 3)}")
print(f"    R²   = {round(r2_lr,   3)}")
print(f"\n  Feature coefficients (positive = raises life expectancy):")
for feat, coef in zip(STRONG_FEATURES, lr_model.coefficients):
    direction = "↑" if coef > 0 else "↓"
    print(f"    {direction} {feat:<40} {round(coef, 4):>8}")

# ── 11. MLlib — Gradient Boosted Trees (captures non-linearity) ───────────────
# WHY: GDP and HIV/AIDS have non-linear effects that LR misses. GBT captures
# interaction terms (e.g. HIV/AIDS × Schooling) automatically.
print("\n  Gradient Boosted Trees (captures non-linear interactions):")
gbt = GBTRegressor(featuresCol="features", labelCol="label",
                   maxIter=50, seed=42)
gbt_model = gbt.fit(train)
preds_gbt = gbt_model.transform(test)

rmse_gbt = RegressionEvaluator(labelCol="label", predictionCol="prediction",
                                metricName="rmse").evaluate(preds_gbt)
r2_gbt   = RegressionEvaluator(labelCol="label", predictionCol="prediction",
                                metricName="r2").evaluate(preds_gbt)
print(f"    RMSE = {round(rmse_gbt, 3)}")
print(f"    R²   = {round(r2_gbt,   3)}")

fi = gbt_model.featureImportances
print(f"\n  GBT Feature Importances (higher = more influential):")
importance_pairs = sorted(zip(STRONG_FEATURES, fi), key=lambda x: -x[1])
for feat, imp in importance_pairs:
    bar = "█" * int(imp * 50)
    print(f"    {feat:<40} {imp:.4f}  {bar}")

# ── 12. EXPORT ────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("STEP 12 — Exporting CSVs for Power BI / Tableau")
print("="*65)

# Full cleaned dataset
df.toPandas().to_csv("results_full.csv", index=False)
print("  ✓ results_full.csv")

# Country-level summary with all strong drivers
spark.sql("""
    SELECT
        Country, Status,
        ROUND(AVG(`Life expectancy`), 2)                          AS avg_life_exp,
        ROUND(AVG(Schooling), 2)                                  AS avg_schooling,
        ROUND(AVG(`Income composition of resources`), 3)          AS avg_income_comp,
        ROUND(AVG(`Adult Mortality`), 1)                          AS avg_adult_mortality,
        ROUND(AVG(`HIV/AIDS`), 3)                                 AS avg_hiv,
        ROUND(AVG(GDP), 0)                                        AS avg_gdp,
        ROUND(AVG(BMI), 2)                                        AS avg_bmi,
        ROUND(AVG(Alcohol), 2)                                    AS avg_alcohol
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL
    GROUP BY Country, Status
    ORDER BY avg_life_exp DESC
""").toPandas().to_csv("results_summary_strong_drivers.csv", index=False)
print("  ✓ results_summary_strong_drivers.csv")

# Year-trend for strong drivers (global average)
spark.sql("""
    SELECT Year,
        ROUND(AVG(`Life expectancy`), 2)                          AS avg_life_exp,
        ROUND(AVG(Schooling), 2)                                  AS avg_schooling,
        ROUND(AVG(`Adult Mortality`), 1)                          AS avg_adult_mortality,
        ROUND(AVG(`HIV/AIDS`), 3)                                 AS avg_hiv
    FROM life_data
    WHERE `Life expectancy` IS NOT NULL
    GROUP BY Year
    ORDER BY Year
""").toPandas().to_csv("results_trend_by_year.csv", index=False)
print("  ✓ results_trend_by_year.csv")

print("\n Analysis complete!")
spark.stop()