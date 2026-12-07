# ============================================================
# EDA + Feature Selection for target QF185001
# ============================================================

library(tidyverse)
library(corrplot)
library(ggcorrplot)
library(DataExplorer)
library(GGally)
library(caret)
library(randomForest)
library(patchwork)
library(scales)
library(Hmisc)
library(readxl)

setwd("~/areas/wp8_9/wp8_dmr/wp8/")

# ============================================================
# 0. PREP — select only relevant numeric columns
# ============================================================



df <- dados_ml |>ungroup() |> mutate(update_all= as.numeric(update_all)) |> 
  select(where(is.numeric)) |>
select(-c(versao, var_perc, total_rem, total_prev, update_versao))
       
target <- "update_all"

stopifnot(target %in% names(df))

# ============================================================
# 1. DATASET OVERVIEW
# ============================================================

cat("\n=== Dimensions ===\n")
dim(df)

cat("\n=== Missing values (%) ===\n")
df |>
  summarise(across(everything(), ~ mean(is.na(.)) * 100)) |>
  pivot_longer(everything(), names_to = "variable", values_to = "pct_missing") |>
  arrange(desc(pct_missing)) |>
  print(n = 50)

# ============================================================
# 2. TARGET DISTRIBUTION
# ============================================================

p_target <- df |>
  ggplot(aes(x = .data[[target]])) +
  geom_histogram(fill = "#2563EB", color = "white", bins = 40, alpha = 0.85) +
  geom_density(aes(y = after_stat(count)), color = "#EF4444", linewidth = 1) +
  labs(
    title = paste("Target Distribution:", target),
    x = target, y = "Frequency"
  ) +
  theme_minimal(base_size = 13)

print(p_target)
ggsave("plot_01_target_distribution.png", p_target, width = 8, height = 5, dpi = 150)

# ============================================================
# 3. MISSING VALUES — VISUAL OVERVIEW
# ============================================================

png("plot_02_missing_values.png", width = 1200, height = 700, res = 120)
plot_missing(df, title = "Missing Values by Variable")
dev.off()

# ============================================================
# 4. CORRELATION MATRIX (all numeric variables)
# ============================================================

df_completo <- df |> drop_na()

cor_matrix <- cor(df_completo, use = "pairwise.complete.obs", method = "pearson")

# --- 4a. Full heatmap (ggcorrplot) ---
p_corr_full <- ggcorrplot(
  cor_matrix,
  method   = "square",
  type     = "lower",
  lab      = FALSE,
  tl.cex   = 7,
  colors   = c("#EF4444", "white", "#2563EB"),
  title    = "Correlation Heatmap (Pearson)",
  legend.title = "r"
) +
  theme(plot.title = element_text(size = 13, face = "bold"))

ggsave("plot_03_correlation_heatmap_full.png", p_corr_full,
       width = 16, height = 14, dpi = 150)
print(p_corr_full)

# --- 4b. Correlations with TARGET only (sorted) ---
cor_target <- cor_matrix[, target] |>
  as.data.frame() |>
  rownames_to_column("variable") |>
  rename(correlation = 2) |>
  filter(variable != target) |>
  arrange(desc(abs(correlation)))

cat("\n=== Top correlations with", target, "===\n")
print(cor_target)

p_cor_target <- cor_target |>
  slice_head(n = 30) |>
  mutate(
    variable  = fct_reorder(variable, correlation),
    direction = ifelse(correlation >= 0, "Positive", "Negative")
  ) |>
  ggplot(aes(x = correlation, y = variable, fill = direction)) +
  geom_col(alpha = 0.85) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
  scale_fill_manual(values = c("Positive" = "#2563EB", "Negative" = "#EF4444")) +
  labs(
    title = paste("Top 30 correlations with", target),
    x = "Pearson r", y = NULL, fill = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

print(p_cor_target)
ggsave("plot_04_target_correlations.png", p_cor_target, width = 9, height = 10, dpi = 150)

# ============================================================
# 5. SCATTER PLOTS — top vars vs target
# ============================================================

top_vars <- cor_target |>
  slice_head(n = 9) |>
  pull(variable)

plots_scatter <- map(top_vars, function(v) {
  df_completo |>
    ggplot(aes(x = .data[[v]], y = .data[[target]])) +
    geom_point(alpha = 0.3, size = 0.8, color = "#2563EB") +
    geom_smooth(method = "lm", color = "#EF4444", se = TRUE, linewidth = 1) +
    labs(title = v, x = v, y = target) +
    theme_minimal(base_size = 10)
})

p_scatter_grid <- wrap_plots(plots_scatter, ncol = 3)
ggsave("plot_05_scatter_top_vars.png", p_scatter_grid, width = 14, height = 12, dpi = 150)
print(p_scatter_grid)

# ============================================================
# 6. TOP VARIABLE DISTRIBUTIONS
# ============================================================

all_top <- cor_target |> slice_head(n = 12) |> pull(variable)

plots_dist <- map(c(target, all_top), function(v) {
  df |>
    ggplot(aes(x = .data[[v]])) +
    geom_histogram(fill = "#2563EB", color = "white", bins = 30, alpha = 0.8) +
    labs(title = v, x = NULL, y = NULL) +
    theme_minimal(base_size = 9)
})

p_dist_grid <- wrap_plots(plots_dist, ncol = 4)
ggsave("plot_06_top_var_distributions.png", p_dist_grid, width = 16, height = 10, dpi = 150)
print(p_dist_grid)

# ============================================================
# 7. FEATURE IMPORTANCE — Quick Random Forest
# ============================================================

df_rf <- df |>
  select(all_of(c(target, names(df)[names(df) != target]))) |>
  drop_na()

if (nrow(df_rf) > 5000) {
  set.seed(42)
  df_rf <- df_rf |> slice_sample(n = 5000)
}

set.seed(42)
rf_model <- randomForest(
  x          = df_rf |> select(-all_of(target)),
  y          = df_rf[[target]],
  ntree      = 200,
  mtry       = floor(sqrt(ncol(df_rf) - 1)),
  importance = TRUE
)

cat("\n=== RF — Variance explained:", round(rf_model$rsq[200] * 100, 1), "% ===\n")

imp_df <- importance(rf_model) |>
  as.data.frame() |>
  rownames_to_column("variable") |>
  arrange(desc(`%IncMSE`))

cat("\n=== Top 20 — Variable Importance (RF) ===\n")
print(imp_df |> slice_head(n = 20))

p_vip <- imp_df |>
  slice_head(n = 25) |>
  mutate(variable = fct_reorder(variable, `%IncMSE`)) |>
  ggplot(aes(x = `%IncMSE`, y = variable)) +
  geom_col(fill = "#7C3AED", alpha = 0.85) +
  labs(
    title    = "Feature Importance — Random Forest",
    subtitle = paste("Target:", target),
    x = "% Increase in MSE", y = NULL
  ) +
  theme_minimal(base_size = 12)

print(p_vip)
ggsave("plot_07_feature_importance_rf.png", p_vip, width = 9, height = 8, dpi = 150)

# ============================================================
# 8. FINAL SHORTLIST — vars meeting both criteria
# ============================================================

top_corr_vars <- cor_target |>
  filter(abs(correlation) > 0.1) |>
  pull(variable)

top_rf_vars <- imp_df |>
  slice_head(n = 20) |>
  pull(variable)

shortlist <- intersect(top_corr_vars, top_rf_vars)

cat("\n\n============================================================\n")
cat("FINAL SHORTLIST — Candidate variables for the model\n")
cat("(correlation |r| > 0.1 AND top-20 RF importance)\n")
cat("============================================================\n")
print(shortlist)

cat("\nNumber of variables in shortlist:", length(shortlist), "\n")

tibble(variable = shortlist) |>
  left_join(cor_target, by = "variable") |>
  left_join(imp_df |> select(variable, pct_inc_mse = `%IncMSE`), by = "variable") |>
  arrange(desc(pct_inc_mse)) |>
  write_csv("shortlist_model_vars.csv")

cat("\nFile 'shortlist_model_vars.csv' saved.\n")
cat("Plots saved as PNG in the working directory.\n")


##
vars <- c("total_rem", "NPS", "VVN")

plots <- lapply(vars, function(v) {
  ggplot(dados_ml, aes(factor(update_all), .data[[v]])) +
    geom_boxplot() +
    scale_y_continuous(trans = scales::pseudo_log_trans(base = 10)) +
    labs(title = paste(v, "by update_all"), x = "update_all", y = v)
})

# 3 gráficos lado a lado
p <- wrap_plots(plots, nrow = 1)
ggsave("boxplots_update_all.png", p, width = 15, height = 5, dpi = 300)
