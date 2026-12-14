/*
 *                This source code is part of
 *
 *                     E  R  K  A  L  E
 *                             -
 *                       HF/DFT from Hel
 *
 * Written by Susi Lehtola, 2010-2026
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License
 * as published by the Free Software Foundation; either version 2
 * of the License, or (at your option) any later version.
 */

#include "aim_wfx.h"
#include "aim_h5.h"

#include "checkpoint.h"
#include "elements.h"
#include "mathf.h"
#include "settings.h"
#include "stringutil.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace erkale_aim {

namespace {

constexpr int kMaxAimAngularMomentum = 6;
constexpr double kOccThreshold = 1e-12;
constexpr double kImagThreshold = 1e-14;

std::string trim_copy(const std::string & s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])))
    ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
    --b;
  return s.substr(a, b - a);
}

std::string derive_export_stem(const std::string & chk_path) {
  const char * env_base = std::getenv("ERKALE_AIM_EXPORT_BASENAME");
  if (env_base && *env_base)
    return std::string(env_base);
  std::filesystem::path p(chk_path);
  std::string stem = p.filename().string();
  const std::string ext = ".chk";
  if (stem.size() > ext.size() &&
      stem.compare(stem.size() - ext.size(), ext.size(), ext) == 0) {
    stem.erase(stem.size() - ext.size());
  }
  return stem.empty() ? std::string("erkale") : stem;
}

void append_formatted_reals(std::ostringstream & oss, const std::vector<double> & vals, size_t offset, size_t count) {
  char buf[64];
  for (size_t i = 0; i < count; ++i) {
    std::snprintf(buf, sizeof(buf), " %.17e", vals[offset + i]);
    oss << buf;
    if (i % 5 == 4 || i + 1 == count)
      oss << '\n';
  }
}

void append_formatted_ints(std::ostringstream & oss, const std::vector<int> & vals, int add_shift) {
  for (size_t i = 0; i < vals.size(); ++i) {
    oss << ' ' << (vals[i] + add_shift);
    if (i % 5 == 4 || i + 1 == vals.size())
      oss << '\n';
  }
}

void write_file_atomic(const std::string & path, const std::string & content) {
  const std::filesystem::path dst(path);
  if (dst.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(dst.parent_path(), ec);
  }
  const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(getpid()));
  FILE * fp = std::fopen(tmp.c_str(), "wb");
  if (!fp) {
    throw std::runtime_error("aim_wfx: unable to open temporary file \"" + tmp + "\": " + std::strerror(errno));
  }
  const size_t nw = std::fwrite(content.data(), 1, content.size(), fp);
  const int ferr = std::ferror(fp);
  std::fclose(fp);
  if (ferr || nw != content.size() || std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    throw std::runtime_error("aim_wfx: failed to write \"" + path + "\"");
  }
}

void project_mos_to_prims(
    const arma::mat & C_ao,
    const std::vector<double> & T_ao_prim,
    size_t n_ao,
    size_t n_prims,
    const std::vector<size_t> & occ_indices,
    std::vector<double> & out_row_major,
    size_t row_offset) {
  for (size_t k = 0; k < occ_indices.size(); ++k) {
    const size_t imo = occ_indices[k];
    double * dst = out_row_major.data() + (row_offset + k) * n_prims;
    std::fill(dst, dst + n_prims, 0.0);
    for (size_t mu = 0; mu < n_ao; ++mu) {
      const double c = C_ao(mu, imo);
      if (c == 0.0)
        continue;
      const double * t_row = T_ao_prim.data() + mu * n_prims;
      for (size_t p = 0; p < n_prims; ++p)
        dst[p] += c * t_row[p];
    }
  }
}

} // namespace

int keith_type_to_lxyz(int ptype, int lxyz_out[3]) {
  static const int tab35[35][3] = {
      {0, 0, 0},
      {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
      {2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1},
      {3, 0, 0}, {0, 3, 0}, {0, 0, 3},
      {2, 1, 0}, {2, 0, 1}, {0, 2, 1},
      {1, 2, 0}, {1, 0, 2}, {0, 1, 2},
      {1, 1, 1},
      {4, 0, 0}, {0, 4, 0}, {0, 0, 4},
      {3, 1, 0}, {3, 0, 1}, {1, 3, 0}, {0, 3, 1}, {1, 0, 3}, {0, 1, 3},
      {2, 2, 0}, {2, 0, 2}, {0, 2, 2},
      {2, 1, 1}, {1, 2, 1}, {1, 1, 2}};

  if (!lxyz_out || ptype < 1)
    return -1;
  if (ptype <= 35) {
    lxyz_out[0] = tab35[ptype - 1][0];
    lxyz_out[1] = tab35[ptype - 1][1];
    lxyz_out[2] = tab35[ptype - 1][2];
    return 0;
  }
  if (ptype <= 56) {
    int rem = ptype - 36;
    for (int lx = 0; lx <= 5; ++lx) {
      const int row_len = 6 - lx;
      if (rem < row_len) {
        lxyz_out[0] = lx;
        lxyz_out[1] = rem;
        lxyz_out[2] = 5 - lx - rem;
        return 0;
      }
      rem -= row_len;
    }
  }
  if (ptype <= 84) {
    int rem = ptype - 57;
    for (int lx = 0; lx <= 6; ++lx) {
      const int row_len = 7 - lx;
      if (rem < row_len) {
        lxyz_out[0] = lx;
        lxyz_out[1] = rem;
        lxyz_out[2] = 6 - lx - rem;
        return 0;
      }
      rem -= row_len;
    }
  }
  return -1;
}

int lxyz_to_keith_type(int lx, int ly, int lz) {
  if (lx < 0 || ly < 0 || lz < 0)
    return -1;
  const int ltot = lx + ly + lz;
  if (ltot <= 4) {
    for (int t = 1; t <= 35; ++t) {
      int e[3] = {0, 0, 0};
      keith_type_to_lxyz(t, e);
      if (e[0] == lx && e[1] == ly && e[2] == lz)
        return t;
    }
    return -1;
  }
  if (ltot == 5)
    return 36 + (lx * (13 - lx)) / 2 + ly;
  if (ltot == 6)
    return 57 + (lx * (15 - lx)) / 2 + ly;
  return 1 + (ltot * (ltot + 1) * (ltot + 2)) / 6 + (lx * (2 * ltot + 3 - lx)) / 2 + ly;
}

AimPrimBasis unfold_basis_primitives(
    const BasisSet & basis,
    std::vector<double> * ao_to_prim_T_out) {
  AimPrimBasis out;
  const std::vector<nucleus_t> nuclei = basis.nuclei();
  out.n_atoms = static_cast<int>(nuclei.size());
  out.atomic_Z.resize(nuclei.size());
  out.atomic_numbers.resize(nuclei.size());
  out.atom_xyz.resize(3 * nuclei.size());
  out.atom_symbols.resize(nuclei.size());
  for (size_t a = 0; a < nuclei.size(); ++a) {
    const double zval = nuclei[a].bsse ? 0.0 : static_cast<double>(nuclei[a].Z);
    out.atomic_Z[a] = zval;
    out.atomic_numbers[a] = zval;
    out.atom_xyz[3 * a + 0] = nuclei[a].r.x;
    out.atom_xyz[3 * a + 1] = nuclei[a].r.y;
    out.atom_xyz[3 * a + 2] = nuclei[a].r.z;
    out.atom_symbols[a] = nuclei[a].symbol;
  }

  struct PrimKey {
    int center;
    int lx, ly, lz;
    double alpha;
  };
  std::vector<PrimKey> keys;
  const std::vector<GaussianShell> & shells = basis.shells_ref();

  auto find_or_add_prim = [&](int center, int lx, int ly, int lz, double alpha) -> size_t {
    const double tol = 1e-12 * (1.0 + std::abs(alpha));
    for (size_t idx = 0; idx < keys.size(); ++idx) {
      if (keys[idx].center == center &&
          keys[idx].lx == lx && keys[idx].ly == ly && keys[idx].lz == lz &&
          std::abs(keys[idx].alpha - alpha) <= tol) {
        return idx;
      }
    }
    keys.push_back({center, lx, ly, lz, alpha});
    return keys.size() - 1;
  };

  // Pass 1: discover unique Cartesian primitives across all shells.
  for (size_t ish = 0; ish < shells.size(); ++ish) {
    const GaussianShell & sh = shells[ish];
    if (sh.am() > kMaxAimAngularMomentum) {
      throw std::runtime_error("aim_wfx: angular momentum l > 6 is not supported by AIM-WFX-3.0.");
    }
    const int cen = static_cast<int>(sh.center_ind());
    const std::vector<contr_t> & contr = sh.contr_ref();
    const std::vector<shellf_t> & cart = sh.cart_ref();
    for (size_t ip = 0; ip < contr.size(); ++ip) {
      if (!(contr[ip].z > 0.0))
        continue;
      for (size_t icart = 0; icart < cart.size(); ++icart) {
        (void)find_or_add_prim(cen, cart[icart].l, cart[icart].m, cart[icart].n, contr[ip].z);
      }
    }
  }

  out.n_prims = static_cast<int>(keys.size());
  out.prim_centers.resize(keys.size());
  out.prim_types.resize(keys.size());
  out.prim_lxyz.resize(3 * keys.size());
  out.prim_exponents.resize(keys.size());
  for (size_t p = 0; p < keys.size(); ++p) {
    out.prim_centers[p] = keys[p].center;
    out.prim_lxyz[3 * p + 0] = keys[p].lx;
    out.prim_lxyz[3 * p + 1] = keys[p].ly;
    out.prim_lxyz[3 * p + 2] = keys[p].lz;
    out.prim_exponents[p] = keys[p].alpha;
    const int kt = lxyz_to_keith_type(keys[p].lx, keys[p].ly, keys[p].lz);
    if (kt < 1) {
      throw std::runtime_error("aim_wfx: failed to map Cartesian primitive exponents to Keith type.");
    }
    out.prim_types[p] = kt;
  }

  if (ao_to_prim_T_out) {
    const size_t n_ao = basis.Nbf();
    const size_t n_prims = keys.size();
    ao_to_prim_T_out->assign(n_ao * n_prims, 0.0);

    for (size_t ish = 0; ish < shells.size(); ++ish) {
      const GaussianShell & sh = shells[ish];
      const int cen = static_cast<int>(sh.center_ind());
      const std::vector<contr_t> & contr = sh.contr_ref();
      const arma::mat & cf = sh.coefs();
      const std::vector<shellf_t> & cart = sh.cart_ref();
      const bool uselm = sh.lm_in_use();
      const size_t n_ctr = sh.Nctr();
      const size_t n_out = uselm ? sh.Nlm() : sh.Ncart();
      const arma::mat tm = uselm ? sh.transmat() : arma::mat();

      for (size_t ip = 0; ip < contr.size(); ++ip) {
        if (!(contr[ip].z > 0.0))
          continue;
        for (size_t icart = 0; icart < cart.size(); ++icart) {
          const size_t p = find_or_add_prim(cen, cart[icart].l, cart[icart].m, cart[icart].n, contr[ip].z);
          const double rn = cart[icart].relnorm;
          for (size_t ic = 0; ic < n_ctr; ++ic) {
            const double w = cf(ip, ic) * rn;
            if (w == 0.0)
              continue;
            if (!uselm) {
              const size_t mu = sh.first_ind() + ic * n_out + icart;
              (*ao_to_prim_T_out)[mu * n_prims + p] += w;
            } else {
              for (size_t ia = 0; ia < n_out; ++ia) {
                const size_t mu = sh.first_ind() + ic * n_out + ia;
                (*ao_to_prim_T_out)[mu * n_prims + p] += tm(ia, icart) * w;
              }
            }
          }
        }
      }
    }
  }

  return out;
}

AimWfxData build_aim_wfx_data_from_checkpoint(
    const std::string & chk_path,
    const Settings * settings_opt,
    const std::string & title_opt) {
  Checkpoint chk(chk_path, false);

  BasisSet basis;
  chk.read(basis);

  int restr_i = 1;
  if (chk.exist("Restricted"))
    chk.read("Restricted", restr_i);
  const bool restricted = (restr_i != 0);

  std::string method = "HF";
  if (chk.exist("Method"))
    chk.read("Method", method);

  energy_t en;
  std::memset(&en, 0, sizeof(en));
  if (chk.exist("Energy"))
    chk.read(en);
  else
    en.Enucr = basis.Enuc();

  int nel = 0, nel_a = 0, nel_b = 0;
  if (chk.exist("Nel")) chk.read("Nel", nel);
  if (chk.exist("Nel-a")) chk.read("Nel-a", nel_a);
  if (chk.exist("Nel-b")) chk.read("Nel-b", nel_b);

  AimWfxData data;
  data.restricted = restricted;
  data.keywords = "GTO";

  std::vector<double> T_ao_prim;
  data.basis = unfold_basis_primitives(basis, &T_ao_prim);
  const size_t n_ao = basis.Nbf();
  const size_t n_prims = static_cast<size_t>(data.basis.n_prims);

  // Extract 1e AO integrals for HDF5 /integrals
  data.n_ao = static_cast<int>(n_ao);
  data.S_ao = chk.exist("S") ? [&]() { arma::mat m; chk.read("S", m); return m; }() : basis.overlap();
  data.T_ao = chk.exist("T") ? [&]() { arma::mat m; chk.read("T", m); return m; }() : basis.kinetic();
  data.V_ao = chk.exist("Vnuc") ? [&]() { arma::mat m; chk.read("Vnuc", m); return m; }() : basis.nuclear();
  if (chk.exist("Hcore"))
    chk.read("Hcore", data.Hcore_ao);
  else
    data.Hcore_ao = data.T_ao + data.V_ao;
  data.dip_ao = basis.moment(1);

  bool has_cw = false;
  bool has_imag = false;

  if (restricted) {
    arma::mat C;
    arma::vec E;
    chk.read("C", C);
    chk.read("E", E);
    if (chk.exist("H"))
      chk.read("H", data.Fock_ao);

    std::vector<double> occs;
    if (chk.exist("occs")) {
      chk.read("occs", occs);
    } else if (chk.exist("occ")) {
      chk.read("occ", occs);
    } else {
      occs.assign(C.n_cols, 0.0);
      for (int i = 0; i < nel_a && static_cast<size_t>(i) < occs.size(); ++i)
        occs[static_cast<size_t>(i)] = 2.0;
    }

    arma::cx_mat CW;
    if (chk.exist("CW.re") && chk.exist("CW.im")) {
      chk.cread("CW", CW);
      if (CW.n_rows == C.n_rows && CW.n_cols > 0) {
        has_cw = true;
        if (rms_norm(arma::imag(CW)) > kImagThreshold)
          has_imag = true;
      }
    }

    std::vector<size_t> occ_idx;
    for (size_t i = 0; i < occs.size() && i < C.n_cols; ++i) {
      if (occs[i] > kOccThreshold)
        occ_idx.push_back(i);
    }
    data.n_mo = static_cast<int>(occ_idx.size());
    data.mo_occ.resize(occ_idx.size());
    data.mo_energy.resize(occ_idx.size());
    data.mo_spin.assign(occ_idx.size(), "Alpha and Beta");
    for (size_t k = 0; k < occ_idx.size(); ++k) {
      const size_t idx = occ_idx[k];
      data.mo_occ[k] = occs[idx];
      data.mo_energy[k] = (idx < E.n_elem) ? E(idx) : 0.0;
    }

    const arma::mat C_re = (has_cw && CW.n_cols >= C.n_cols) ? arma::real(CW) : C;
    data.mo_prim_re.resize(occ_idx.size() * n_prims, 0.0);
    project_mos_to_prims(C_re, T_ao_prim, n_ao, n_prims, occ_idx, data.mo_prim_re, 0);
    if (has_imag) {
      const arma::mat C_im = arma::imag(CW);
      data.mo_prim_im.resize(occ_idx.size() * n_prims, 0.0);
      project_mos_to_prims(C_im, T_ao_prim, n_ao, n_prims, occ_idx, data.mo_prim_im, 0);
    }
  } else {
    arma::mat Ca, Cb;
    arma::vec Ea, Eb;
    chk.read("Ca", Ca);
    chk.read("Cb", Cb);
    chk.read("Ea", Ea);
    chk.read("Eb", Eb);
    if (chk.exist("Ha"))
      chk.read("Ha", data.Fock_ao);

    std::vector<double> occa, occb;
    if (chk.exist("occa")) {
      chk.read("occa", occa);
    } else {
      occa.assign(Ca.n_cols, 0.0);
      for (int i = 0; i < nel_a && static_cast<size_t>(i) < occa.size(); ++i)
        occa[static_cast<size_t>(i)] = 1.0;
    }
    if (chk.exist("occb")) {
      chk.read("occb", occb);
    } else {
      occb.assign(Cb.n_cols, 0.0);
      for (int i = 0; i < nel_b && static_cast<size_t>(i) < occb.size(); ++i)
        occb[static_cast<size_t>(i)] = 1.0;
    }

    arma::cx_mat CWa, CWb;
    bool has_cwa = false, has_cwb = false;
    if (chk.exist("CWa.re") && chk.exist("CWa.im")) {
      chk.cread("CWa", CWa);
      if (CWa.n_rows == Ca.n_rows && CWa.n_cols >= Ca.n_cols) {
        has_cwa = true;
        has_cw = true;
        if (rms_norm(arma::imag(CWa)) > kImagThreshold)
          has_imag = true;
      }
    }
    if (chk.exist("CWb.re") && chk.exist("CWb.im")) {
      chk.cread("CWb", CWb);
      if (CWb.n_rows == Cb.n_rows && CWb.n_cols >= Cb.n_cols) {
        has_cwb = true;
        has_cw = true;
        if (rms_norm(arma::imag(CWb)) > kImagThreshold)
          has_imag = true;
      }
    }

    std::vector<size_t> occ_a_idx, occ_b_idx;
    for (size_t i = 0; i < occa.size() && i < Ca.n_cols; ++i) {
      if (occa[i] > kOccThreshold)
        occ_a_idx.push_back(i);
    }
    for (size_t i = 0; i < occb.size() && i < Cb.n_cols; ++i) {
      if (occb[i] > kOccThreshold)
        occ_b_idx.push_back(i);
    }

    const size_t na = occ_a_idx.size();
    const size_t nb = occ_b_idx.size();
    data.n_mo = static_cast<int>(na + nb);
    data.mo_occ.resize(na + nb);
    data.mo_energy.resize(na + nb);
    data.mo_spin.resize(na + nb);

    for (size_t k = 0; k < na; ++k) {
      const size_t idx = occ_a_idx[k];
      data.mo_occ[k] = occa[idx];
      data.mo_energy[k] = (idx < Ea.n_elem) ? Ea(idx) : 0.0;
      data.mo_spin[k] = "Alpha";
    }
    for (size_t k = 0; k < nb; ++k) {
      const size_t idx = occ_b_idx[k];
      data.mo_occ[na + k] = occb[idx];
      data.mo_energy[na + k] = (idx < Eb.n_elem) ? Eb(idx) : 0.0;
      data.mo_spin[na + k] = "Beta";
    }

    const arma::mat Ca_re = has_cwa ? arma::real(CWa) : Ca;
    const arma::mat Cb_re = has_cwb ? arma::real(CWb) : Cb;
    data.mo_prim_re.resize((na + nb) * n_prims, 0.0);
    project_mos_to_prims(Ca_re, T_ao_prim, n_ao, n_prims, occ_a_idx, data.mo_prim_re, 0);
    project_mos_to_prims(Cb_re, T_ao_prim, n_ao, n_prims, occ_b_idx, data.mo_prim_re, na);

    if (has_imag) {
      data.mo_prim_im.resize((na + nb) * n_prims, 0.0);
      if (has_cwa)
        project_mos_to_prims(arma::imag(CWa), T_ao_prim, n_ao, n_prims, occ_a_idx, data.mo_prim_im, 0);
      if (has_cwb)
        project_mos_to_prims(arma::imag(CWb), T_ao_prim, n_ao, n_prims, occ_b_idx, data.mo_prim_im, na);
    }
  }

  double sum_occ = 0.0;
  double sum_a = 0.0;
  double sum_b = 0.0;
  for (int i = 0; i < data.n_mo; ++i) {
    const double occ = data.mo_occ[static_cast<size_t>(i)];
    sum_occ += occ;
    if (data.mo_spin[static_cast<size_t>(i)] == "Alpha")
      sum_a += occ;
    else if (data.mo_spin[static_cast<size_t>(i)] == "Beta")
      sum_b += occ;
    else {
      sum_a += 0.5 * occ;
      sum_b += 0.5 * occ;
    }
  }

  data.n_electrons = sum_occ;
  data.n_alpha_electrons = (nel_a > 0 || nel_b > 0) ? nel_a : static_cast<int>(std::llround(sum_a));
  data.n_beta_electrons = (nel_a > 0 || nel_b > 0) ? nel_b : static_cast<int>(std::llround(sum_b));

  double z_tot = 0.0;
  for (double z : data.basis.atomic_Z)
    z_tot += z;
  data.net_charge = z_tot - data.n_electrons;

  if (settings_opt && settings_opt->is_int("Multiplicity"))
    data.multiplicity = settings_opt->get_int("Multiplicity");
  else
    data.multiplicity = std::abs(data.n_alpha_electrons - data.n_beta_electrons) + 1;

  data.energy_tot = en.E;
  data.e_kin = en.Ekin;
  data.e_nuc_rep = (en.Enucr != 0.0) ? en.Enucr : basis.Enuc();
  data.virial_ratio = (std::abs(en.Ekin) > 1e-12) ? (-(en.E - en.Ekin) / en.Ekin) : 2.0;

  const bool is_hf = (stricmp(method, "HF") == 0);
  const bool is_rohf = (stricmp(method, "ROHF") == 0);
  const bool is_pz = (settings_opt && settings_opt->is_bool("PZ") && settings_opt->get_bool("PZ")) || has_cw;

  if (is_hf)
    data.model = restricted ? "RHF" : "UHF";
  else if (is_rohf)
    data.model = "ROHF";
  else if (is_pz)
    data.model = (restricted ? std::string("RPZ-SIC/") : std::string("UPZ-SIC/")) + method;
  else
    data.model = (restricted ? std::string("RKS/") : std::string("UKS/")) + method;

  if (data.n_electrons <= 1.0 + 1e-10) {
    data.xc_tier = 0; // AIM_XC_NONE (exact 1e)
    data.pair_density_unavailable = false;
  } else if (is_hf || is_rohf) {
    data.xc_tier = 4; // AIM_XC_HF_EXCHANGE
    data.pair_density_unavailable = false;
  } else {
    data.xc_tier = 3; // AIM_XC_KS_DFT
    data.pair_density_unavailable = true;
  }

  if (settings_opt) {
    if (settings_opt->is_string("EField")) {
      const arma::vec ef = settings_opt->get_vec("EField");
      if (ef.n_elem == 3) {
        for (int k = 0; k < 3; ++k) {
          data.ext_efield[k] = ef(static_cast<arma::uword>(k));
          if (data.ext_efield[k] != 0.0)
            data.has_ext_field = true;
        }
      }
    }
    if (settings_opt->is_double("LinearE")) {
      const double le = settings_opt->get_double("LinearE");
      if (le != 0.0) {
        data.ext_efield[2] += le;
        data.has_ext_field = true;
      }
    }
    if (settings_opt->is_double("LinearB")) {
      const double lb = settings_opt->get_double("LinearB");
      if (lb != 0.0) {
        data.ext_bfield[2] = lb;
        data.has_ext_field = true;
      }
    }
    if (settings_opt->is_string("Confinement")) {
      const arma::vec cf = settings_opt->get_vec("Confinement");
      if (cf.n_elem == 3) {
        for (int k = 0; k < 3; ++k)
          data.confinement[k] = cf(static_cast<arma::uword>(k));
      }
    }
  }

  if (!title_opt.empty()) {
    data.title = trim_copy(title_opt);
  } else {
    data.title = "ERKALE " + data.model + " (" + std::to_string(data.basis.n_atoms) + " atoms)";
  }

  return data;
}

std::string serialize_aim_wfx(const AimWfxData & data) {
  if (data.basis.n_atoms < 1 || data.basis.n_prims < 1 || data.n_mo < 1) {
    throw std::runtime_error("aim_wfx: cannot serialize empty wavefunction.");
  }

  std::ostringstream oss;
  char buf[128];

  oss << "<Title>\n " << (data.title.empty() ? "ERKALE Wavefunction" : data.title) << "\n</Title>\n";
  oss << "<Keywords>\n " << (data.keywords.empty() ? "GTO" : data.keywords) << "\n</Keywords>\n";
  oss << "<Number of Nuclei>\n " << data.basis.n_atoms << "\n</Number of Nuclei>\n";
  oss << "<Number of Primitives>\n " << data.basis.n_prims << "\n</Number of Primitives>\n";
  oss << "<Number of Occupied Molecular Orbitals>\n " << data.n_mo << "\n</Number of Occupied Molecular Orbitals>\n";

  std::snprintf(buf, sizeof(buf), " %.17e", data.net_charge);
  oss << "<Net Charge>\n" << buf << "\n</Net Charge>\n";

  if (std::abs(data.n_electrons) < 1e9 &&
      std::abs(data.n_electrons - std::floor(data.n_electrons + 0.5)) <= 1e-6) {
    oss << "<Number of Electrons>\n " << static_cast<long>(std::floor(data.n_electrons + 0.5)) << "\n</Number of Electrons>\n";
  } else {
    std::snprintf(buf, sizeof(buf), " %.12f", data.n_electrons);
    oss << "<Number of Electrons>\n" << buf << "\n</Number of Electrons>\n";
  }

  oss << "<Number of Alpha Electrons>\n " << data.n_alpha_electrons << "\n</Number of Alpha Electrons>\n";
  oss << "<Number of Beta Electrons>\n " << data.n_beta_electrons << "\n</Number of Beta Electrons>\n";
  oss << "<Electronic Spin Multiplicity>\n " << data.multiplicity << "\n</Electronic Spin Multiplicity>\n";
  oss << "<Model>\n " << data.model << "\n</Model>\n";

  oss << "<Atomic Numbers>\n";
  for (double z : data.basis.atomic_numbers) {
    oss << ' ' << static_cast<int>(std::floor(z + 0.5)) << '\n';
  }
  oss << "</Atomic Numbers>\n";

  oss << "<Nuclear Charges>\n";
  for (double z : data.basis.atomic_Z) {
    std::snprintf(buf, sizeof(buf), " %.17e", z);
    oss << buf << '\n';
  }
  oss << "</Nuclear Charges>\n";

  oss << "<Nuclear Cartesian Coordinates>\n";
  for (int a = 0; a < data.basis.n_atoms; ++a) {
    std::snprintf(buf, sizeof(buf), " %.17e %.17e %.17e",
                  data.basis.atom_xyz[3 * static_cast<size_t>(a) + 0],
                  data.basis.atom_xyz[3 * static_cast<size_t>(a) + 1],
                  data.basis.atom_xyz[3 * static_cast<size_t>(a) + 2]);
    oss << buf << '\n';
  }
  oss << "</Nuclear Cartesian Coordinates>\n";

  oss << "<Primitive Centers>\n";
  append_formatted_ints(oss, data.basis.prim_centers, 1);
  oss << "</Primitive Centers>\n";

  oss << "<Primitive Types>\n";
  append_formatted_ints(oss, data.basis.prim_types, 0);
  oss << "</Primitive Types>\n";

  oss << "<Primitive Exponents>\n";
  append_formatted_reals(oss, data.basis.prim_exponents, 0, data.basis.prim_exponents.size());
  oss << "</Primitive Exponents>\n";

  oss << "<Molecular Orbital Occupation Numbers>\n";
  for (double occ : data.mo_occ) {
    std::snprintf(buf, sizeof(buf), " %.17e", occ);
    oss << buf << '\n';
  }
  oss << "</Molecular Orbital Occupation Numbers>\n";

  if (static_cast<int>(data.mo_energy.size()) == data.n_mo) {
    oss << "<Molecular Orbital Energies>\n";
    for (double ene : data.mo_energy) {
      std::snprintf(buf, sizeof(buf), " %.17e", ene);
      oss << buf << '\n';
    }
    oss << "</Molecular Orbital Energies>\n";
  }

  if (static_cast<int>(data.mo_spin.size()) == data.n_mo) {
    oss << "<Molecular Orbital Spin Types>\n";
    for (const std::string & sp : data.mo_spin) {
      oss << ' ' << sp << '\n';
    }
    oss << "</Molecular Orbital Spin Types>\n";
  }

  const size_t n_prims = static_cast<size_t>(data.basis.n_prims);
  oss << "<Molecular Orbital Primitive Coefficients>\n";
  for (int im = 0; im < data.n_mo; ++im) {
    oss << "<MO Number>\n " << (im + 1) << "\n</MO Number>\n";
    append_formatted_reals(oss, data.mo_prim_re, static_cast<size_t>(im) * n_prims, n_prims);
  }
  oss << "</Molecular Orbital Primitive Coefficients>\n";

  if (data.mo_prim_im.size() == static_cast<size_t>(data.n_mo) * n_prims) {
    oss << "<Molecular Orbital Primitive Coefficients Imag>\n";
    for (int im = 0; im < data.n_mo; ++im) {
      oss << "<MO Number>\n " << (im + 1) << "\n</MO Number>\n";
      append_formatted_reals(oss, data.mo_prim_im, static_cast<size_t>(im) * n_prims, n_prims);
    }
    oss << "</Molecular Orbital Primitive Coefficients Imag>\n";
  }

  std::snprintf(buf, sizeof(buf), " %.17e", data.energy_tot);
  oss << "<Energy = T + Vne + Vee + Vnn>\n" << buf << "\n</Energy = T + Vne + Vee + Vnn>\n";
  std::snprintf(buf, sizeof(buf), " %.17e", data.virial_ratio);
  oss << "<Virial Ratio (-V/T)>\n" << buf << "\n</Virial Ratio (-V/T)>\n";

  oss << "<AIM Extended WFX Version>\n AIM-WFX-3.0  ERKALE\n</AIM Extended WFX Version>\n";
  oss << "<PGA Extended WFX Version>\n PGA-WFX-2.0  ERKALE\n</PGA Extended WFX Version>\n";
  oss << "<AIM XC Tier>\n " << data.xc_tier << "\n</AIM XC Tier>\n";

  oss << "<Primitive Exponents Lx Ly Lz>\n";
  for (int i = 0; i < data.basis.n_prims; ++i) {
    const size_t off = 3 * static_cast<size_t>(i);
    oss << ' ' << data.basis.prim_lxyz[off + 0]
        << ' ' << data.basis.prim_lxyz[off + 1]
        << ' ' << data.basis.prim_lxyz[off + 2] << '\n';
  }
  oss << "</Primitive Exponents Lx Ly Lz>\n";

  if (data.has_ext_field) {
    std::snprintf(buf, sizeof(buf), " %.15e %.15e %.15e",
                  data.ext_efield[0], data.ext_efield[1], data.ext_efield[2]);
    oss << "<External Electromagnetic Fields>\n" << buf << '\n';
    std::snprintf(buf, sizeof(buf), " %.15e %.15e %.15e",
                  data.ext_bfield[0], data.ext_bfield[1], data.ext_bfield[2]);
    oss << buf << "\n</External Electromagnetic Fields>\n";
  }

  if (data.pair_density_unavailable) {
    oss << "<AIM Pair Density Unavailable>\n 1\n</AIM Pair Density Unavailable>\n";
  }
  if (data.no_exchange) {
    oss << "<AIM No Exchange>\n 1\n</AIM No Exchange>\n";
  }

  oss << "<End of WFX File>\n";
  return oss.str();
}

void write_aim_wfx(const std::string & out_path, const AimWfxData & data) {
  write_file_atomic(out_path, serialize_aim_wfx(data));
}

void export_checkpoint_to_wfx(
    const std::string & chk_path,
    const std::string & out_wfx_path,
    const Settings * settings_opt,
    const std::string & title_opt) {
  const AimWfxData data = build_aim_wfx_data_from_checkpoint(chk_path, settings_opt, title_opt);
  write_aim_wfx(out_wfx_path, data);
}

void maybe_export_aim_from_env(const std::string & chk_path, const Settings & settings) {
  const char * env_dir = std::getenv("ERKALE_AIM_EXPORT_DIR");
  if (!env_dir || !*env_dir)
    return;
  if (chk_path.empty() || !file_exists(chk_path))
    return;

  try {
    const std::filesystem::path dir(env_dir);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string stem = derive_export_stem(chk_path);
    const AimWfxData data = build_aim_wfx_data_from_checkpoint(chk_path, &settings, stem);
    write_aim_wfx((dir / (stem + ".wfx")).string(), data);
    write_aim_h5((dir / (stem + ".aim.h5")).string(), data);
  } catch (const std::exception & exc) {
    std::fprintf(stderr, "ERKALE_AIM_EXPORT_DIR warning: %s\n", exc.what());
  }
}

} // namespace erkale_aim
