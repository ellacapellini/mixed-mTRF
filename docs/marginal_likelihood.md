# Collapsed patient-level likelihood (the "-ss" models)

Unit = patient p. theta_p = [h0_p; h1_p] (length 2L). Data enter only through A_p = X'X, b_p = X'y, yty_p, n_p and the noise sd s_p:
log p(data_p | theta_p) = -n/2 log 2pi - n log s - (yty - 2 theta'b + theta'A theta)/(2 s^2).

Prior: theta_p = mu + d_p,  mu ~ N(0, S_pop S_pop'),  d_p ~ N(0, S_p S_p'),  S = blockdiag_k(sd_k B_k),
B_k = chol(K_k(ell_k)) for a GP or the raised-cosine basis Phi for Model A.

With Lam = A/s^2, beta = b/s^2, c = yty/s^2 and theta = mu + d:

1. Integrate d_p. Let M_p = I + S_p' Lam S_p (Cholesky C_p), W_p = S_p M_p^-1 S_p'. Then
   p(data_p | mu) = exp(-n/2 log 2pi - n log s - c/2 + beta'W beta/2 - logdet(M_p)/2) * exp(mu'nu_p - mu'Q_p mu/2)
   with Q_p = Lam - Lam W Lam and nu_p = beta - Lam W beta.
2. Integrate mu with Q = sum Q_p, nu = sum nu_p:
   log p = sum_p const_p - logdet(I + S_pop' Q S_pop)/2 + nu' S_pop (I + S_pop' Q S_pop)^-1 S_pop' nu / 2.
3. Given the hyperparameters, mu | data = S_pop eta, eta ~ N( (I + S_pop'Q S_pop)^-1 S_pop' nu , (I + S_pop'Q S_pop)^-1 )  -> exact draws.

Checked against the brute-force Gaussian log density of the stacked data (tests/test_models.py, agreement ~1e-13).

Noise sd: by default the plug-in residual sd of each patient's full least-squares fit ("noise=plugin"). With ~10^5 samples it is pinned to
~0.1 %; sampling it (even centred) adds stiff dimensions and drove NUTS to tree depth 9-10 with step size ~5e-4. Plug-in: depth ~3, step ~0.6.
