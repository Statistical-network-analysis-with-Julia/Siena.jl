#!/usr/bin/env Rscript
# Golden fixture: CREATION and MAINTENANCE (endowment) effects in RSiena.
#
# Regenerate from the package root (targets, eight simulation runs, twenty fits):
#
#   Rscript test/fixtures/r/s50_creation_endow.R > test/fixtures/s50_creation_endow.toml
#
# Three blocks.
#
# 1. TARGETS. For every network effect of the s50_targets.R catalogues (directed,
#    undirected, two-mode) RSiena's effects table is asked whether the effect has
#    `type = "endow"` / `type = "creation"` rows; where it has, RSiena:::getTargets
#    gives the two target statistics (summed over periods). `<kind>_specs` lists the
#    effects with such rows, `<kind>_unavailable` those without.
#
# 2. DYNAMICS. Models with creation and maintenance effects simulated at a fixed
#    parameter vector (simOnly), mean and sd of every simulated statistic frozen:
#    the pin of the direction-dependent objective function (see s50_dynamics.R).
#    Entry format "variable|shortName|interaction1|parm|type|theta".
#
# 3. FITS. Twenty siena07 fits of a model with reciprocity as evaluation AND
#    maintenance effect (conditional, the default for one dependent variable):
#    mean and seed-to-seed sd of the estimates, standard errors and rates.
suppressMessages(library(RSiena))
seed <- 20261210L
n3 <- 1000L
n_fits <- 20L

sym <- function(m) { m[m > 1] <- 0; pmax(m, t(m)) }
dc <- matrix(0, 50, 50)
for (i in 1:50) for (j in 1:50) dc[i, j] <- ((i * 7 + j * 3) %% 5)
fr2 <- array(0, dim = c(50, 50, 3))
for (w in 1:3) for (i in 1:50) for (j in 1:50)
    if (i != j && ((i * 7 + j * 3 + w) %% 11) == 0) fr2[i, j, w] <- 1
tm <- array(0, dim = c(50, 12, 3))
for (w in 1:3) for (i in 1:50) for (ev in 1:12)
    if (((i * 5 + ev * 7 + w * (i %% 3 + ev)) %% 9) < 2) tm[i, ev, w] <- 1
dce <- matrix(0, 50, 12)
for (i in 1:50) for (ev in 1:12) dce[i, ev] <- (i + 2 * ev) %% 4
fr <- array(c(s501, s502, s503), dim = c(50, 50, 3))
frs <- array(c(sym(s501), sym(s502), sym(s503)), dim = c(50, 50, 3))
actors <- sienaNodeSet(50, nodeSetName = "actors")
events <- sienaNodeSet(12, nodeSetName = "events")

# ---- 1. targets -------------------------------------------------------------
cat_data <- list(
    directed = sienaDataCreate(friendship = sienaDependent(fr), fr2 = sienaDependent(fr2),
                               alcohol = sienaDependent(s50a, type = "behavior"),
                               smoke1 = coCovar(s50s[, 1]), dc = coDyadCovar(dc)),
    undirected = sienaDataCreate(friendship = sienaDependent(frs),
                                 alcohol = sienaDependent(s50a, type = "behavior"),
                                 smoke1 = coCovar(s50s[, 1]), dc = coDyadCovar(dc + t(dc))),
    twomode = sienaDataCreate(
        aff = sienaDependent(tm, type = "bipartite", nodeSet = c("actors", "events")),
        alcohol = sienaDependent(s50a, type = "behavior", nodeSet = "actors"),
        smoke1 = coCovar(s50s[, 1], nodeSet = "actors"),
        dce = coDyadCovar(dce, nodeSets = c("actors", "events"), type = "bipartite"),
        nodeSets = list(actors, events)))
sp <- function(var) function(sn, i1 = "", parm = "") sprintf("%s|%s|%s|%s", var, sn, i1, parm)
f <- sp("friendship"); af <- sp("aff")
covar <- c("egoX", "egoSqX", "altX", "altSqX", "simX", "sameX", "diffX", "diffSqX",
           "absDiffX", "higher", "egoXaltX", "egoPlusAltX", "sameXRecip",
           "simRecipX", "simXTransTrip")
ucovar <- covar[1:12]
catalogue <- list(
    directed = unname(c(
        f("density"), f("recip"), f("transTrip"), f("transMedTrip"), f("transRecTrip"),
        f("cycle3"), f("transTies"), f("between"), f("nbrDist2"), f("denseTriads"),
        f("inPop"), f("inPopSqrt"), f("outPop"), f("outPopSqrt"), f("inAct"),
        f("inActSqrt"), f("outAct"), f("outActSqrt"), f("outTrunc"), f("outIso"),
        f("isolateNet"), f("gwespFF"), f("gwespBB"), f("gwespFB"), f("gwdspFF"),
        sapply(covar, f, i1 = "smoke1"), sapply(covar, f, i1 = "alcohol"),
        f("X", "dc"), f("crprod", "fr2"), f("crprodRecip", "fr2"))),
    undirected = unname(c(
        f("density"), f("transTriads"), f("transTies"), f("between"), f("nbrDist2"),
        f("gwesp"), f("inPop"), f("inPopSqrt"), f("outAct"), f("outActSqrt"),
        f("degPlus"), f("outTrunc"), f("outIso"), f("isolateNet"),
        sapply(ucovar, f, i1 = "smoke1"), sapply(ucovar, f, i1 = "alcohol"),
        f("X", "dc"))),
    twomode = c(
        af("density"), af("cycle4"), af("inPop"), af("inPopSqrt"), af("outAct"),
        af("outActSqrt"), af("outTrunc"), af("outIso"), af("egoX", "smoke1"),
        af("egoSqX", "smoke1"), af("egoX", "alcohol"), af("egoSqX", "alcohol"),
        af("X", "dce")))

change_targets <- function(d, spec) {
    p <- strsplit(spec, "|", fixed = TRUE)[[1]]
    if (length(p) < 4) p <- c(p, rep("", 4 - length(p)))
    e <- getEffects(d)
    e$include <- e$shortName == "Rate" & e$type == "rate"
    id <- sapply(c("endow", "creation"), function(type)
        which(e$name == p[1] & e$shortName == p[2] & e$interaction1 == p[3] & e$type == type)[1])
    if (anyNA(id)) return(NULL)
    e$include[id] <- TRUE
    tg <- RSiena:::getTargets(d, e)
    rowSums(tg)[match(id, which(e$include))]
}

# ---- 2. dynamics ------------------------------------------------------------
dyn_data <- list(
    net = sienaDataCreate(friendship = sienaDependent(fr), smoke1 = coCovar(s50s[, 1]),
                          dc = coDyadCovar(dc)),
    und = sienaDataCreate(friendship = sienaDependent(frs), smoke1 = coCovar(s50s[, 1]),
                          dc = coDyadCovar(dc + t(dc))),
    twomode = sienaDataCreate(
        aff = sienaDependent(tm, type = "bipartite", nodeSet = c("actors", "events")),
        smoke1 = coCovar(s50s[, 1], nodeSet = "actors"),
        dce = coDyadCovar(dce, nodeSets = c("actors", "events"), type = "bipartite"),
        nodeSets = list(actors, events)))
base <- list(
    net = c("friendship|Rate||1|rate|6", "friendship|Rate||2|rate|5",
            "friendship|density|||eval|-2.2", "friendship|recip|||eval|1.6"),
    und = c("friendship|Rate||1|rate|2.4", "friendship|Rate||2|rate|2",
            "friendship|density|||eval|-1.9"),
    twomode = c("aff|Rate||1|rate|6", "aff|Rate||2|rate|6", "aff|density|||eval|-1.2"))
g <- function(sn, theta, type, i1 = "", parm = "", var = "friendship")
    sprintf("%s|%s|%s|%s|%s|%s", var, sn, i1, parm, type, theta)
models <- list(
    e1 = list("net", c(g("recip", 1.0, "endow"), g("transTrip", 0.3, "eval"),
                       g("transTrip", 0.3, "creation"))),
    e2 = list("net", c(g("density", 0.5, "creation"), g("cycle3", -0.4, "endow"),
                       g("transTies", 0.5, "creation"), g("simX", 0.8, "endow", "smoke1"))),
    e3 = list("net", c(g("inPop", 0.08, "creation"), g("outAct", -0.08, "endow"),
                       g("inAct", 0.1, "creation"), g("outPop", -0.15, "endow"),
                       g("egoX", 0.3, "creation", "smoke1"))),
    e4 = list("net", c(g("gwespFF", 0.8, "creation"), g("gwespBB", 0.4, "endow"),
                       g("transMedTrip", 0.2, "endow"), g("transRecTrip", 0.3, "creation"),
                       g("X", 0.15, "endow", "dc"))),
    e5 = list("net", c(g("altX", 0.3, "endow", "smoke1"), g("sameX", 0.4, "creation", "smoke1"),
                       g("sameXRecip", 0.5, "endow", "smoke1"),
                       g("simXTransTrip", 0.6, "creation", "smoke1"),
                       g("inPopSqrt", 0.3, "endow"), g("outActSqrt", -0.2, "creation"))),
    ue1 = list("und", c(g("density", -0.6, "endow"), g("transTriads", 0.5, "creation"),
                        g("simX", 0.6, "endow", "smoke1"))),
    ue2 = list("und", c(g("gwesp", 0.6, "endow"), g("inPop", 0.05, "creation"),
                        g("degPlus", 0.03, "endow"), g("transTies", 0.3, "creation"),
                        g("X", 0.1, "creation", "dc"))),
    te1 = list("twomode", c(g("inPop", 0.05, "creation", var = "aff"),
                            g("outAct", -0.05, "endow", var = "aff"),
                            g("egoX", 0.3, "endow", "smoke1", var = "aff"),
                            g("X", 0.2, "creation", "dce", var = "aff"),
                            g("density", 0.4, "creation", var = "aff"))))

run_model <- function(dname, entries) {
    d <- dyn_data[[dname]]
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
            if (p[4] != "") e$parm[id] <- as.numeric(p[4])
        }
        e$include[id] <- TRUE
        e$initialValue[id] <- as.numeric(p[6])
        pos[k] <- e$effectNumber[id]
    }
    alg <- NULL
    invisible(capture.output(
        alg <- sienaAlgorithmCreate(projname = NULL, nsub = 0, n3 = n3, simOnly = TRUE,
                                    cond = FALSE, seed = seed), type = "output"))
    ans <- NULL
    invisible(capture.output(
        ans <- siena07(alg, data = d, effects = e, batch = TRUE, verbose = FALSE,
                       silent = TRUE, useCluster = FALSE), type = "output"))
    col <- match(pos, ans$requestedEffects$effectNumber)
    stopifnot(!anyNA(col),
              isTRUE(all.equal(as.numeric(ans$theta[col]),
                               as.numeric(sapply(strsplit(entries, "|", fixed = TRUE),
                                                 function(p) p[6])))))
    list(mean = as.numeric(ans$targets[col] + colMeans(ans$sf)[col]),
         sd = as.numeric(apply(ans$sf, 2, sd)[col]))
}

# ---- 3. fits ----------------------------------------------------------------
fd <- sienaDataCreate(friendship = sienaDependent(fr), smoke1 = coCovar(s50s[, 1]))
fe <- getEffects(fd)
fe <- includeEffects(fe, transTrip, name = "friendship", verbose = FALSE)
fe <- includeEffects(fe, recip, type = "endow", name = "friendship", verbose = FALSE)
fe <- includeEffects(fe, simX, interaction1 = "smoke1", name = "friendship", verbose = FALSE)
fit_once <- function(s) {
    alg <- NULL
    invisible(capture.output(
        alg <- sienaAlgorithmCreate(projname = NULL, seed = s, nsub = 4, n3 = 1000),
        type = "output"))
    ans <- NULL
    invisible(capture.output(
        ans <- siena07(alg, data = fd, effects = fe, batch = TRUE, verbose = FALSE,
                       silent = TRUE, useCluster = FALSE, returnDeps = FALSE),
        type = "output"))
    ans
}
fits <- lapply(seed + seq_len(n_fits), fit_once)
stopifnot(fits[[1]]$cconditional)
theta <- t(sapply(fits, function(a) a$theta))
se <- t(sapply(fits, function(a) sqrt(diag(a$covtheta))))
rate <- t(sapply(fits, function(a) a$rate))
vrate <- t(sapply(fits, function(a) a$vrate))
tconv <- sapply(fits, function(a) a$tconv.max)
stopifnot(all(tconv < 0.25))

# ---- output -----------------------------------------------------------------
num <- function(x) paste(sprintf("%.17g", x), collapse = ", ")
strs <- function(x) paste(sprintf('"%s"', x), collapse = ", ")
cat('name = "s50_creation_endow"\n\n[provenance]\n')
cat(sprintf('r_version = "%s"\n', as.character(getRversion())))
cat(sprintf('rsiena_version = "%s"\n', as.character(packageVersion("RSiena"))))
cat(sprintf("seed = %d\n", seed))
cat('script = "test/fixtures/r/s50_creation_endow.R"\n')
cat(sprintf('date = "%s"\n', format(Sys.Date())))
cat('dataset = "RSiena::s50 (friendship, alcohol, smoke1), symmetrised s50, deterministic fr2, two-mode panel and dyadic covariates"\n')
cat('method = "RSiena:::getTargets for type endow/creation; siena07(simOnly) at fixed theta; twenty conditional siena07 fits (nsub=4, n3=1000)"\n')
cat("\n[tolerance]\n# Targets are deterministic; simulations and fits are compared by Monte-Carlo tests.\ndefault = 1e-9\n")
cat("\n[values]\n")
for (kind in names(catalogue)) {
    res <- lapply(catalogue[[kind]], function(s) change_targets(cat_data[[kind]], s))
    ok <- !sapply(res, is.null)
    cat(sprintf("%s_specs = [%s]\n", kind, strs(catalogue[[kind]][ok])))
    cat(sprintf("%s_endow = [%s]\n", kind, num(sapply(res[ok], function(x) x[1]))))
    cat(sprintf("%s_creation = [%s]\n", kind, num(sapply(res[ok], function(x) x[2]))))
    cat(sprintf("%s_unavailable = [%s]\n", kind, strs(catalogue[[kind]][!ok])))
}
cat(sprintf("n3 = %d\nmodels = [%s]\n", n3, strs(names(models))))
for (key in names(models)) {
    entries <- c(base[[models[[key]][[1]]]], models[[key]][[2]])
    r <- run_model(models[[key]][[1]], entries)
    cat(sprintf('%s_data = "%s"\n', key, models[[key]][[1]]))
    cat(sprintf("%s_entries = [%s]\n", key, strs(entries)))
    cat(sprintf("%s_mean = [%s]\n", key, num(r$mean)))
    cat(sprintf("%s_sd = [%s]\n", key, num(r$sd)))
}
cat(sprintf("n_fits = %d\n", n_fits))
cat(sprintf("fit_effect_names = [%s]\n", strs(paste(fits[[1]]$effects$effectName,
                                                    fits[[1]]$effects$type))))
cat(sprintf("coefficients = [%s]\n", num(colMeans(theta))))
cat(sprintf("coefficients_seed_sd = [%s]\n", num(apply(theta, 2, sd))))
cat(sprintf("std_errors = [%s]\n", num(colMeans(se))))
cat(sprintf("std_errors_seed_sd = [%s]\n", num(apply(se, 2, sd))))
cat(sprintf("rates = [%s]\n", num(colMeans(rate))))
cat(sprintf("rates_seed_sd = [%s]\n", num(apply(rate, 2, sd))))
cat(sprintf("rate_std_errors = [%s]\n", num(colMeans(vrate))))
cat(sprintf("rate_std_errors_seed_sd = [%s]\n", num(apply(vrate, 2, sd))))
cat(sprintf("tconv_max = [%s]\n", num(tconv)))
