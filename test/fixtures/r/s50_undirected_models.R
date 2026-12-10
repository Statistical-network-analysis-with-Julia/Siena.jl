#!/usr/bin/env Rscript
# Golden fixture: the DECISION RULES for undirected networks (RSiena modelType 3-6).
#
# Regenerate from the package root (five simulation runs, sixty fits):
#
#   Rscript test/fixtures/r/s50_undirected_models.R > test/fixtures/s50_undirected_models.toml
#
# RSiena's modelType for a symmetric network (Snijders & Pickup 2017; Snijders &
# Steglich 2026, ch. 18): 2 = forcing (D.1, the default, pinned by s50_dynamics.R and
# s50_siena07_undirected.R), 3 = initiative (M.1), 4 = pairwise forcing (D.2),
# 5 = pairwise mutual (M.2), 6 = pairwise joint (C.2).
#
# 1. DYNAMICS. One model per model type simulated at a fixed parameter vector
#    (simOnly, unconditional), mean and sd of every simulated statistic frozen
#    (see s50_dynamics.R). Entry format "variable|shortName|interaction1|parm|type|theta".
#
#    MODEL TYPE 5 is simulated on an UP-ONLY panel with effects whose contribution
#    to tie creation is never positive. RSiena 1.6.6 computes the partner's
#    probability in NetworkVariable::calculateModelTypeBProbabilities as
#    1/(1 + exp(x)) instead of 1/(1 + exp(-x)) when its logit x is positive, so
#    its type-5 dynamics agree with the definition (create with p_i p_j, dissolve
#    with 1 - (1-p_i)(1-p_j)) only where that branch is never taken. On the
#    ordinary panel (m5bug, kept to document the difference) they do not.
#
# 2. FITS. Twenty conditional siena07 fits for each of the model types 3, 4 and 6
#    (density, transitive triads, smoke1 similarity): mean and seed-to-seed sd of
#    the estimates, standard errors and rates. RSiena simulates the conditioning
#    variable with rate parameter 1 and reports the mean stopping time as `rate`
#    (and its sd as `vrate`). For the pairwise types the total rate is
#    proportional to the SQUARE of the rate parameter (n(n-1) rho^2, as the
#    unconditional simulations of block 1 confirm), so there the rate parameter
#    is sqrt(rate) and its standard error vrate / (2 sqrt(rate)); the Julia test
#    applies that transformation to `fit4_*` and `fit6_*`.
suppressMessages(library(RSiena))
seed <- 20261211L
n3 <- 1000L
n_fits <- 20L

sym <- function(m) { m[m > 1] <- 0; pmax(m, t(m)) }
w <- list(sym(s501), sym(s502), sym(s503))
frs <- array(c(w[[1]], w[[2]], w[[3]]), dim = c(50, 50, 3))
cum <- array(c(w[[1]], pmax(w[[1]], w[[2]]), pmax(w[[1]], w[[2]], w[[3]])), dim = c(50, 50, 3))
datasets <- list(
    und = sienaDataCreate(friendship = sienaDependent(frs), smoke1 = coCovar(s50s[, 1])),
    und_up = sienaDataCreate(friendship = sienaDependent(cum), smoke1 = coCovar(s50s[, 1])))
stopifnot(all(attr(datasets$und_up$depvars$friendship, "uponly")))

g <- function(sn, theta, type = "eval", i1 = "", parm = "")
    sprintf("friendship|%s|%s|%s|%s|%s", sn, i1, parm, type, theta)
rates <- function(r1, r2) c(sprintf("friendship|Rate||1|rate|%s", r1),
                            sprintf("friendship|Rate||2|rate|%s", r2))
models <- list(
    m3 = list("und", 3L, c(rates(3, 2.5), g("density", -1.5), g("transTriads", 0.5),
                           g("simX", 0.6, i1 = "smoke1"), g("inPop", 0.05, "creation"))),
    m4 = list("und", 4L, c(rates(0.45, 0.4), g("density", -2.3), g("transTriads", 0.4),
                           g("simX", 0.5, i1 = "smoke1"), g("transTies", 0.3, "creation"))),
    m6 = list("und", 6L, c(rates(0.45, 0.4), g("density", -1.2), g("transTriads", 0.2),
                           g("simX", 0.3, i1 = "smoke1"), g("density", -0.2, "endow"))),
    m5 = list("und_up", 5L, c(rates(0.5, 0.45), g("inPop", -0.25),
                              g("absDiffX", -0.4, i1 = "smoke1"))),
    m5bug = list("und", 5L, c(rates(0.4, 0.35), g("density", -1.2))))

run_model <- function(dname, mt, entries) {
    d <- datasets[[dname]]
    e <- getEffects(d)
    e$include <- FALSE
    pos <- integer(length(entries))
    for (k in seq_along(entries)) {
        p <- strsplit(entries[k], "|", fixed = TRUE)[[1]]
        if (p[2] == "Rate") {
            id <- which(e$name == p[1] & e$shortName == "Rate" & e$type == "rate")[as.integer(p[4])]
        } else {
            id <- which(e$name == p[1] & e$shortName == p[2] & e$interaction1 == p[3] &
                        e$type == p[5])
            stopifnot(length(id) == 1)
        }
        e$include[id] <- TRUE
        e$initialValue[id] <- as.numeric(p[6])
        pos[k] <- e$effectNumber[id]
    }
    alg <- NULL
    invisible(capture.output(
        alg <- sienaAlgorithmCreate(projname = NULL, nsub = 0, n3 = n3, simOnly = TRUE,
                                    cond = FALSE, seed = seed,
                                    modelType = c(friendship = mt)), type = "output"))
    ans <- NULL
    invisible(capture.output(
        ans <- siena07(alg, data = d, effects = e, batch = TRUE, verbose = FALSE,
                       silent = TRUE, useCluster = FALSE), type = "output"))
    col <- match(pos, ans$requestedEffects$effectNumber)
    stopifnot(!anyNA(col))
    list(mean = as.numeric(ans$targets[col] + colMeans(ans$sf)[col]),
         sd = as.numeric(apply(ans$sf, 2, sd)[col]))
}

fe <- getEffects(datasets$und)
fe <- includeEffects(fe, transTriads, name = "friendship", verbose = FALSE)
fe <- includeEffects(fe, simX, interaction1 = "smoke1", name = "friendship", verbose = FALSE)
fit_once <- function(s, mt) {
    alg <- NULL
    invisible(capture.output(
        alg <- sienaAlgorithmCreate(projname = NULL, seed = s, nsub = 4, n3 = 1000,
                                    modelType = c(friendship = mt)), type = "output"))
    ans <- NULL
    invisible(capture.output(
        ans <- siena07(alg, data = datasets$und, effects = fe, batch = TRUE,
                       verbose = FALSE, silent = TRUE, useCluster = FALSE,
                       returnDeps = FALSE), type = "output"))
    ans
}

num <- function(x) paste(sprintf("%.17g", x), collapse = ", ")
strs <- function(x) paste(sprintf('"%s"', x), collapse = ", ")
out <- character()
for (key in names(models)) {
    m <- models[[key]]
    r <- run_model(m[[1]], m[[2]], m[[3]])
    out <- c(out, sprintf('%s_data = "%s"', key, m[[1]]),
             sprintf("%s_model_type = %d", key, m[[2]]),
             sprintf("%s_entries = [%s]", key, strs(m[[3]])),
             sprintf("%s_mean = [%s]", key, num(r$mean)),
             sprintf("%s_sd = [%s]", key, num(r$sd)))
}
for (mt in c(3L, 4L, 6L)) {
    fits <- lapply(seed + 100L * mt + seq_len(n_fits), fit_once, mt = mt)
    stopifnot(all(fits[[1]]$modelType == mt), fits[[1]]$cconditional)
    theta <- t(sapply(fits, function(a) a$theta))
    se <- t(sapply(fits, function(a) sqrt(diag(a$covtheta))))
    rate <- t(sapply(fits, function(a) a$rate))
    vrate <- t(sapply(fits, function(a) a$vrate))
    tconv <- sapply(fits, function(a) a$tconv.max)
    k <- sprintf("fit%d", mt)
    out <- c(out,
        sprintf("%s_coefficients = [%s]", k, num(colMeans(theta))),
        sprintf("%s_coefficients_seed_sd = [%s]", k, num(apply(theta, 2, sd))),
        sprintf("%s_std_errors = [%s]", k, num(colMeans(se))),
        sprintf("%s_std_errors_seed_sd = [%s]", k, num(apply(se, 2, sd))),
        sprintf("%s_rates = [%s]", k, num(colMeans(rate))),
        sprintf("%s_rates_seed_sd = [%s]", k, num(apply(rate, 2, sd))),
        sprintf("%s_rate_std_errors = [%s]", k, num(colMeans(vrate))),
        sprintf("%s_rate_std_errors_seed_sd = [%s]", k, num(apply(vrate, 2, sd))),
        sprintf("%s_tconv_max = [%s]", k, num(tconv)))
}

cat('name = "s50_undirected_models"\n\n[provenance]\n')
cat(sprintf('r_version = "%s"\n', as.character(getRversion())))
cat(sprintf('rsiena_version = "%s"\n', as.character(packageVersion("RSiena"))))
cat(sprintf("seed = %d\n", seed))
cat('script = "test/fixtures/r/s50_undirected_models.R"\n')
cat(sprintf('date = "%s"\n', format(Sys.Date())))
cat('dataset = "RSiena::s50 friendship, symmetrised (and its cumulative, up-only version); smoke1"\n')
cat('method = "sienaAlgorithmCreate(modelType = 3..6): siena07(simOnly) at fixed theta; twenty conditional siena07 fits per model type 3, 4, 6 (nsub=4, n3=1000)"\n')
cat("\n[tolerance]\n# Monte-Carlo comparisons; see the Julia testsets.\ndefault = 0.0\n")
cat("\n[values]\n")
cat(sprintf("n3 = %d\nn_fits = %d\nmodels = [%s]\nfit_model_types = [3, 4, 6]\n", n3, n_fits,
            strs(names(models))))
cat(sprintf("fit_effect_names = [%s]\n", strs(fe$effectName[fe$include & fe$type != "rate"])))
cat(out, sep = "\n")
