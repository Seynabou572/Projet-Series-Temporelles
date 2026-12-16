# =============================================================================
# PROJET DE SÉRIES TEMPORELLES - PRODUCTION ÉLECTRIQUE
# =============================================================================

# Chargement des bibliothèques
library(forecast)
library(ggplot2)
library(tseries)
library(TTR)

# -----------------------------------------------------------------------------
# 1. IMPORTATION ET PRÉPARATION DES DONNÉES
# -----------------------------------------------------------------------------

# Lecture des données
data <- read.csv("Base-Production_Electrique.csv", sep = ";")
data$DATE <- as.Date(data$DATE, format = "%d/%m/%Y")
data$DATE
# Création de la série temporelle
ts_data <- ts(data$PRODUCTION, start = c(1985, 1), frequency = 12)

# Affichage de la série brute
plot(ts_data, main = "Production électrique mensuelle (1985-2018)", 
     ylab = "Production", xlab = "Temps")

# -----------------------------------------------------------------------------
# 2. DÉCOMPOSITION ET ANALYSE DE LA TENDANCE
# -----------------------------------------------------------------------------

# Décomposition classique
decomp <- decompose(ts_data)

par(mfrow = c(4, 1), mar = c(4, 4, 2, 1))
plot(ts_data, main = "Série originale", ylab = "Production")
plot(decomp$trend, main = "Tendance", ylab = "Tendance")
plot(decomp$seasonal, main = "Composante saisonnière", ylab = "Saisonnalité")
plot(decomp$random, main = "Composante aléatoire", ylab = "Résidus")

# Décomposition STL (plus robuste)
decomp_stl <- stl(ts_data, s.window = "periodic")
plot(decomp_stl, main = "Décomposition STL")

# Modèle linéaire simple
time_index <- 1:length(ts_data)
lm_simple <- lm(ts_data ~ time_index)
summary_lm_simple <- summary(lm_simple)
summary_lm_simple

# Modèle linéaire multiple avec saisonnalité
months <- factor(cycle(ts_data))
lm_multiple <- lm(ts_data ~ time_index + months)
summary_lm_multiple <- summary(lm_multiple)
summary_lm_multiple

# Comparaison des modèles
comparison <- anova(lm_simple, lm_multiple)

# Affichage des résultats
cat("=== COMPARAISON DES MODÈLES ===\n")
cat("R² modèle simple:", round(summary_lm_simple$r.squared, 4), "\n")
cat("R² modèle multiple:", round(summary_lm_multiple$r.squared, 4), "\n")
cat("p-value de comparaison:", comparison$`Pr(>F)`[2], "\n")

# Graphiques des ajustements
par(mfrow = c(2, 1), mar = c(4, 4, 2, 1))
plot(ts_data, main = "Ajustement linéaire simple", ylab = "Production")
abline(lm_simple, col = "red", lwd = 2)

plot(ts_data, main = "Ajustement linéaire multiple avec saisonnalité", ylab = "Production")
lines(fitted(lm_multiple), col = "blue", lwd = 2)
legend("topleft", legend = "Modèle multiple", col = "blue", lty = 1)

# -----------------------------------------------------------------------------
# 3. ÉTUDE DE LA SAISONNALITÉ
# -----------------------------------------------------------------------------

# Composante saisonnière
seasonal_component <- decomp$seasonal
plot(seasonal_component, main = "Composante saisonnière", ylab = "Saisonnalité")

# Moyennes mensuelles
monthly_means <- tapply(ts_data, cycle(ts_data), mean)
month_names <- month.abb

par(mfrow = c(1, 1))
barplot(monthly_means, names.arg = month_names, 
        main = "Production moyenne par mois",
        ylab = "Production", col = "lightblue")

# Boxplot par mois
boxplot(ts_data ~ cycle(ts_data), names = month_names,
        main = "Distribution de la production par mois",
        xlab = "Mois", ylab = "Production")

# -----------------------------------------------------------------------------
# 4. MODÉLISATION ARIMA (BOX-JENKINS)
# -----------------------------------------------------------------------------

# Test de stationnarité
adf_test <- adf.test(ts_data)
cat("Test ADF (série originale): p-value =", adf_test$p.value, "\n")

# Différenciation
ts_data_diff <- diff(ts_data)
adf_test_diff <- adf.test(na.omit(ts_data_diff))
cat("Test ADF (série différenciée): p-value =", adf_test_diff$p.value, "\n")

# ACF et PACF de la série différenciée
par(mfrow = c(2, 1))
acf(na.omit(ts_data_diff), main = "ACF - Série différenciée")
pacf(na.omit(ts_data_diff), main = "PACF - Série différenciée")

# Sélection automatique du modèle ARIMA
auto_arima <- auto.arima(ts_data, seasonal = TRUE, stepwise = TRUE, approximation = TRUE)
summary_auto_arima <- summary(auto_arima)

cat("=== MODÈLE ARIMA SÉLECTIONNÉ ===\n")
print(auto_arima)

# Diagnostic du modèle
checkresiduals(auto_arima)

# -----------------------------------------------------------------------------
# 5. VALIDATION PAR APPRENTISSAGE
# -----------------------------------------------------------------------------

# Division des données (85% apprentissage, 15% test)
n <- length(ts_data)
train_size <- floor(0.85 * n)
train <- window(ts_data, end = c(1985 + (train_size-1)%/%12, (train_size-1)%%12 + 1))
test <- window(ts_data, start = c(1985 + train_size%/%12, train_size%%12 + 1))

# Entraînement du modèle sur la base d'apprentissage
arima_train <- auto.arima(train, seasonal = TRUE)

# Prévision sur la période de test
forecast_test <- forecast(arima_train, h = length(test))

# Évaluation des performances
accuracy_test <- accuracy(forecast_test, test)
cat("=== PERFORMANCES SUR L'ENSEMBLE DE TEST ===\n")
print(accuracy_test)

# Graphique de validation
plot(forecast_test, main = "Validation du modèle - Prévision vs Réel")
lines(test, col = "red")
legend("topleft", legend = c("Prévision", "Réel"), 
       col = c("blue", "red"), lty = 1)

# -----------------------------------------------------------------------------
# 6. PRÉVISIONS ARIMA
# -----------------------------------------------------------------------------

# Ré-entraînement sur toutes les données
final_arima <- auto.arima(ts_data, seasonal = TRUE)

# Prévision 1 an (12 mois)
forecast_1y <- forecast(final_arima, h = 12)

# Prévision 3 ans (36 mois)
forecast_3y <- forecast(final_arima, h = 36)

# Graphiques des prévisions
par(mfrow = c(2, 1))
plot(forecast_1y, main = "Prévision ARIMA - 1 an", 
     ylab = "Production", xlab = "Temps")
plot(forecast_3y, main = "Prévision ARIMA - 3 ans", 
     ylab = "Production", xlab = "Temps")

# -----------------------------------------------------------------------------
# 7. PRÉVISION PAR LISSAGE EXPONENTIEL
# -----------------------------------------------------------------------------

# Lissage exponentiel de Holt-Winters
hw_model <- HoltWinters(ts_data)

# Prévisions
hw_forecast_1y <- forecast(hw_model, h = 12)
hw_forecast_3y <- forecast(hw_model, h = 36)

# Comparaison graphique ARIMA vs Lissage
par(mfrow = c(2, 1))

# Prévision 1 an
plot(forecast_1y, main = "Comparaison ARIMA vs Lissage - 1 an")
lines(hw_forecast_1y$mean, col = "red", lwd = 2)
legend("topleft", legend = c("ARIMA", "Lissage exponentiel"), 
       col = c("blue", "red"), lty = 1)

# Prévision 3 ans
plot(forecast_3y, main = "Comparaison ARIMA vs Lissage - 3 ans")
lines(hw_forecast_3y$mean, col = "red", lwd = 2)
legend("topleft", legend = c("ARIMA", "Lissage exponentiel"), 
       col = c("blue", "red"), lty = 1)

# -----------------------------------------------------------------------------
# 8. SYNTHÈSE DES RÉSULTATS
# -----------------------------------------------------------------------------

cat("=== SYNTHÈSE DU PROJET ===\n")
cat("1. Tendance: ", ifelse(summary_lm_simple$coefficients[2,1] > 0, "Haussière", "Baissière"), "\n")
cat("2. Saisonnalité: Présente et significative\n")
cat("3. Meilleur modèle ARIMA: ", arimaorder(final_arima), "\n")
cat("4. RMSE sur ensemble test: ", round(accuracy_test[2,2], 2), "\n")
cat("5. Prévision à 1 an (dernier point): ", round(forecast_1y$mean[12], 2), "\n")
cat("6. Prévision à 3 ans (dernier point): ", round(forecast_3y$mean[36], 2), "\n")

# Sauvegarde des résultats
results <- list(
  modele_simple = lm_simple,
  modele_multiple = lm_multiple,
  modele_arima = final_arima,
  modele_lissage = hw_model,
  prevision_1y_arima = forecast_1y,
  prevision_3y_arima = forecast_3y,
  prevision_1y_lissage = hw_forecast_1y,
  prevision_3y_lissage = hw_forecast_3y
)

save(results, file = "resultats_projet_series_temporelles.RData")

cat("\n=== ANALYSE TERMINÉE ===\n")
cat("Les résultats ont été sauvegardés dans 'resultats_projet_series_temporelles.RData'\n")

# Réinitialisation des paramètres graphiques
par(mfrow = c(1, 1))

