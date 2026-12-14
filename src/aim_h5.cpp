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

#include "aim_h5.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <pthread.h>
#include <stdexcept>
#include <unistd.h>
#include <vector>

extern "C" {
#include <hdf5.h>
}

namespace erkale_aim {

namespace {

constexpr double kAimCAu = 137.035999084;

pthread_once_t g_h5_mu_once = PTHREAD_ONCE_INIT;
pthread_mutex_t g_h5_io_mu;

void init_h5_mutex() {
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&g_h5_io_mu, &attr);
  pthread_mutexattr_destroy(&attr);
}

struct H5MutexGuard {
  H5MutexGuard() { aim_h5_io_lock(); }
  ~H5MutexGuard() { aim_h5_io_unlock(); }
  H5MutexGuard(const H5MutexGuard &) = delete;
  H5MutexGuard & operator=(const H5MutexGuard &) = delete;
};

hid_t make_fapl_v110() {
  hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
  if (fapl < 0)
    return -1;
  (void)H5Pset_fclose_degree(fapl, H5F_CLOSE_STRONG);
#ifdef H5F_LIBVER_V110
  if (H5Pset_libver_bounds(fapl, H5F_LIBVER_V110, H5F_LIBVER_V110) < 0) {
    H5Pclose(fapl);
    return -1;
  }
#else
  if (H5Pset_libver_bounds(fapl, H5F_LIBVER_LATEST, H5F_LIBVER_LATEST) < 0) {
    H5Pclose(fapl);
    return -1;
  }
#endif
  return fapl;
}

hid_t make_fcpl() {
  hid_t fcpl = H5Pcreate(H5P_FILE_CREATE);
  if (fcpl < 0)
    return -1;
  (void)H5Pset_link_creation_order(fcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
  (void)H5Pset_attr_creation_order(fcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
  return fcpl;
}

hid_t make_gcpl() {
  hid_t gcpl = H5Pcreate(H5P_GROUP_CREATE);
  if (gcpl < 0)
    return -1;
  (void)H5Pset_link_creation_order(gcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
  (void)H5Pset_attr_creation_order(gcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
  return gcpl;
}

hid_t group_create(hid_t loc, const char * name) {
  hid_t gcpl = make_gcpl();
  hid_t g = (gcpl >= 0)
                ? H5Gcreate2(loc, name, H5P_DEFAULT, gcpl, H5P_DEFAULT)
                : H5Gcreate2(loc, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  if (gcpl >= 0)
    H5Pclose(gcpl);
  return g;
}

bool put_str_attr(hid_t loc, const char * name, const std::string & val) {
  const size_t len = val.size() + 1u;
  hid_t tid = H5Tcopy(H5T_C_S1);
  hid_t sid = H5Screate(H5S_SCALAR);
  if (tid < 0 || sid < 0) {
    if (tid >= 0) H5Tclose(tid);
    if (sid >= 0) H5Sclose(sid);
    return false;
  }
  herr_t st = H5Tset_size(tid, len);
  if (st >= 0) st = H5Tset_strpad(tid, H5T_STR_NULLTERM);
  hid_t aid = (st >= 0) ? H5Acreate2(loc, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT) : -1;
  if (aid >= 0) {
    st = H5Awrite(aid, tid, val.c_str());
    H5Aclose(aid);
  } else {
    st = -1;
  }
  H5Sclose(sid);
  H5Tclose(tid);
  return st >= 0;
}

bool put_i32_attr(hid_t loc, const char * name, int32_t val) {
  hid_t sid = H5Screate(H5S_SCALAR);
  if (sid < 0)
    return false;
  hid_t aid = H5Acreate2(loc, name, H5T_STD_I32LE, sid, H5P_DEFAULT, H5P_DEFAULT);
  herr_t st = (aid >= 0) ? H5Awrite(aid, H5T_NATIVE_INT32, &val) : -1;
  if (aid >= 0) H5Aclose(aid);
  H5Sclose(sid);
  return aid >= 0 && st >= 0;
}

bool put_i32_scalar(hid_t loc, const char * name, int32_t val) {
  hid_t sid = H5Screate(H5S_SCALAR);
  if (sid < 0)
    return false;
  hid_t did = H5Dcreate2(loc, name, H5T_STD_I32LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) : -1;
  if (did >= 0) H5Dclose(did);
  H5Sclose(sid);
  return did >= 0 && st >= 0;
}

bool put_f64_scalar(hid_t loc, const char * name, double val) {
  hid_t sid = H5Screate(H5S_SCALAR);
  if (sid < 0)
    return false;
  hid_t did = H5Dcreate2(loc, name, H5T_IEEE_F64LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) : -1;
  if (did >= 0) H5Dclose(did);
  H5Sclose(sid);
  return did >= 0 && st >= 0;
}

bool put_str_scalar(hid_t loc, const char * name, const std::string & val) {
  const size_t len = val.size() + 1u;
  hid_t tid = H5Tcopy(H5T_C_S1);
  hid_t sid = H5Screate(H5S_SCALAR);
  if (tid < 0 || sid < 0) {
    if (tid >= 0) H5Tclose(tid);
    if (sid >= 0) H5Sclose(sid);
    return false;
  }
  herr_t st = H5Tset_size(tid, len);
  if (st >= 0) st = H5Tset_strpad(tid, H5T_STR_NULLTERM);
  hid_t did = (st >= 0) ? H5Dcreate2(loc, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) : -1;
  if (did >= 0) {
    st = H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, val.c_str());
    H5Dclose(did);
  } else {
    st = -1;
  }
  H5Sclose(sid);
  H5Tclose(tid);
  return st >= 0;
}

bool put_i32_arr(hid_t loc, const char * name, int rank, const hsize_t * dims, const int32_t * buf) {
  hid_t sid = H5Screate_simple(rank, dims, nullptr);
  if (sid < 0)
    return false;
  hid_t did = H5Dcreate2(loc, name, H5T_STD_I32LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) : -1;
  if (did >= 0) H5Dclose(did);
  H5Sclose(sid);
  return did >= 0 && st >= 0;
}

bool put_u8_arr(hid_t loc, const char * name, int rank, const hsize_t * dims, const uint8_t * buf) {
  hid_t sid = H5Screate_simple(rank, dims, nullptr);
  if (sid < 0)
    return false;
  hid_t did = H5Dcreate2(loc, name, H5T_STD_U8LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) : -1;
  if (did >= 0) H5Dclose(did);
  H5Sclose(sid);
  return did >= 0 && st >= 0;
}

bool put_f64_arr(hid_t loc, const char * name, int rank, const hsize_t * dims, const double * buf) {
  hid_t sid = H5Screate_simple(rank, dims, nullptr);
  if (sid < 0)
    return false;
  hid_t did = H5Dcreate2(loc, name, H5T_IEEE_F64LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) : -1;
  if (did >= 0) H5Dclose(did);
  H5Sclose(sid);
  return did >= 0 && st >= 0;
}

bool put_str_arr(hid_t loc, const char * name, size_t n, size_t stride, const char * fixed_buf) {
  hsize_t dims[1] = {static_cast<hsize_t>(n)};
  hid_t tid = H5Tcopy(H5T_C_S1);
  hid_t sid = H5Screate_simple(1, dims, nullptr);
  if (tid < 0 || sid < 0) {
    if (tid >= 0) H5Tclose(tid);
    if (sid >= 0) H5Sclose(sid);
    return false;
  }
  herr_t st = H5Tset_size(tid, stride);
  if (st >= 0) st = H5Tset_strpad(tid, H5T_STR_NULLTERM);
  hid_t did = (st >= 0) ? H5Dcreate2(loc, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) : -1;
  if (did >= 0) {
    st = H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, fixed_buf);
    H5Dclose(did);
  } else {
    st = -1;
  }
  H5Sclose(sid);
  H5Tclose(tid);
  return st >= 0;
}

std::vector<double> arma_mat_to_row_major(const arma::mat & m) {
  const size_t nr = m.n_rows;
  const size_t nc = m.n_cols;
  std::vector<double> out(nr * nc);
  for (size_t i = 0; i < nr; ++i)
    for (size_t j = 0; j < nc; ++j)
      out[i * nc + j] = m(i, j);
  return out;
}

} // namespace

void aim_h5_io_lock() {
  (void)pthread_once(&g_h5_mu_once, init_h5_mutex);
  (void)pthread_mutex_lock(&g_h5_io_mu);
}

void aim_h5_io_unlock() {
  (void)pthread_once(&g_h5_mu_once, init_h5_mutex);
  (void)pthread_mutex_unlock(&g_h5_io_mu);
}

void write_aim_h5(const std::string & out_path, const AimWfxData & data) {
  if (out_path.empty() || data.basis.n_atoms < 1 || data.basis.n_prims < 1 || data.n_mo < 1) {
    throw std::runtime_error("aim_h5: invalid empty wavefunction or output path.");
  }

  const std::string raw_wfx = serialize_aim_wfx(data);
  const std::filesystem::path dst(out_path);
  if (dst.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(dst.parent_path(), ec);
  }
  const std::string tmp_path = out_path + ".tmp." + std::to_string(static_cast<long>(getpid()));

  bool ok = false;
  {
    H5MutexGuard lock;
    H5E_auto2_t old_func = nullptr;
    void * old_client = nullptr;
    (void)H5Eget_auto2(H5E_DEFAULT, &old_func, &old_client);
    (void)H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);

    hid_t fcpl = make_fcpl();
    hid_t fapl = make_fapl_v110();
    hid_t fid = (fcpl >= 0 && fapl >= 0)
                    ? H5Fcreate(tmp_path.c_str(), H5F_ACC_TRUNC, fcpl, fapl)
                    : -1;
    if (fcpl >= 0) H5Pclose(fcpl);
    if (fapl >= 0) H5Pclose(fapl);

    if (fid >= 0) {
      ok = put_str_attr(fid, "format", "aimh5") &&
           put_str_attr(fid, "format_name", "AIM HDF5") &&
           put_str_attr(fid, "format_version", "1.0.0") &&
           put_str_attr(fid, "container_kind", "single_molecule") &&
           put_str_attr(fid, "units", "hartree_atomic_units") &&
           put_i32_attr(fid, "index_base", 0) &&
           put_str_attr(fid, "producer", "ERKALE") &&
           put_str_attr(fid, "hdf5_libver", "v110") &&
           put_str_attr(fid, "source_format", "AIM-WFX-3.0") &&
           put_str_attr(fid, "title", data.title);

      hid_t g_geom   = ok ? group_create(fid, "geometry") : -1;
      hid_t g_sys    = ok ? group_create(fid, "system") : -1;
      hid_t g_bas    = ok ? group_create(fid, "basis") : -1;
      hid_t g_orb    = ok ? group_create(fid, "orbitals") : -1;
      hid_t g_rdm    = ok ? group_create(fid, "rdm") : -1;
      hid_t g_fld    = ok ? group_create(fid, "fields") : -1;
      hid_t g_mc     = ok ? group_create(fid, "multicomponent") : -1;
      hid_t g_int    = ok ? group_create(fid, "integrals") : -1;
      hid_t g_approx = ok ? group_create(fid, "approx_density") : -1;
      hid_t g_aim    = ok ? group_create(fid, "aim") : -1;
      hid_t g_meta   = ok ? group_create(fid, "metadata") : -1;
      hid_t g_traj   = ok ? group_create(fid, "trajectory") : -1;
      hid_t g_resp   = ok ? group_create(fid, "response") : -1;
      hid_t g_pass   = ok ? group_create(fid, "wfx_passthrough") : -1;

      if (g_geom < 0 || g_sys < 0 || g_bas < 0 || g_orb < 0 || g_rdm < 0 || g_fld < 0 ||
          g_mc < 0 || g_int < 0 || g_approx < 0 || g_aim < 0 || g_meta < 0 ||
          g_traj < 0 || g_resp < 0 || g_pass < 0) {
        ok = false;
      }

      // 1. /geometry
      if (ok) {
        const int32_t nat = static_cast<int32_t>(data.basis.n_atoms);
        const hsize_t d_a[1] = {static_cast<hsize_t>(nat)};
        const hsize_t d_c[2] = {static_cast<hsize_t>(nat), 3};
        ok = put_i32_scalar(g_geom, "n_atoms", nat) &&
             put_f64_arr(g_geom, "atomic_numbers", 1, d_a, data.basis.atomic_numbers.data()) &&
             put_f64_arr(g_geom, "nuclear_charges", 1, d_a, data.basis.atomic_Z.data()) &&
             put_f64_arr(g_geom, "coordinates_bohr", 2, d_c, data.basis.atom_xyz.data());
      }

      // 2. /system
      if (ok) {
        ok = put_str_scalar(g_sys, "title", data.title) &&
             put_str_scalar(g_sys, "keywords", data.keywords) &&
             put_str_scalar(g_sys, "model", data.model) &&
             put_f64_scalar(g_sys, "net_charge", data.net_charge) &&
             put_f64_scalar(g_sys, "n_electrons", data.n_electrons) &&
             put_i32_scalar(g_sys, "is_four_component", 0) &&
             put_i32_scalar(g_sys, "is_spinor", 0) &&
             put_i32_scalar(g_sys, "is_spin_free", 1) &&
             put_f64_scalar(g_sys, "c_au", kAimCAu) &&
             put_f64_scalar(g_sys, "xc_trunc_residual", 0.0) &&
             put_f64_scalar(g_sys, "horizon_lambda_c", 0.0) &&
             put_i32_scalar(g_sys, "pair_density_unavailable", data.pair_density_unavailable ? 1 : 0) &&
             put_i32_scalar(g_sys, "no_exchange", data.no_exchange ? 1 : 0) &&
             put_i32_scalar(g_sys, "xc_tier", static_cast<int32_t>(data.xc_tier)) &&
             put_f64_scalar(g_sys, "energy_hartree", data.energy_tot) &&
             put_f64_scalar(g_sys, "virial_ratio", data.virial_ratio) &&
             put_i32_scalar(g_sys, "n_alpha_electrons", static_cast<int32_t>(data.n_alpha_electrons)) &&
             put_i32_scalar(g_sys, "n_beta_electrons", static_cast<int32_t>(data.n_beta_electrons)) &&
             put_i32_scalar(g_sys, "multiplicity", static_cast<int32_t>(data.multiplicity)) &&
             put_str_scalar(g_sys, "pga_extended_wfx_version", "PGA-WFX-2.0  ERKALE") &&
             put_str_scalar(g_sys, "aim_extended_wfx_version", "AIM-WFX-3.0  ERKALE");
      }

      // 3. /basis/electronic_scalar/unrolled_primitives
      if (ok) {
        hid_t g_es = group_create(g_bas, "electronic_scalar");
        hid_t g_up = (g_es >= 0) ? group_create(g_es, "unrolled_primitives") : -1;
        if (g_es < 0 || g_up < 0) {
          ok = false;
        } else {
          const int32_t np = static_cast<int32_t>(data.basis.n_prims);
          std::vector<int32_t> ctr(static_cast<size_t>(np));
          std::vector<int32_t> lx(static_cast<size_t>(np));
          std::vector<int32_t> ly(static_cast<size_t>(np));
          std::vector<int32_t> lz(static_cast<size_t>(np));
          for (int32_t i = 0; i < np; ++i) {
            const size_t ui = static_cast<size_t>(i);
            ctr[ui] = static_cast<int32_t>(data.basis.prim_centers[ui]);
            lx[ui] = static_cast<int32_t>(data.basis.prim_lxyz[3 * ui + 0]);
            ly[ui] = static_cast<int32_t>(data.basis.prim_lxyz[3 * ui + 1]);
            lz[ui] = static_cast<int32_t>(data.basis.prim_lxyz[3 * ui + 2]);
          }
          const hsize_t dp[1] = {static_cast<hsize_t>(np)};
          ok = put_i32_scalar(g_up, "n_primitives", np) &&
               put_i32_arr(g_up, "center_index", 1, dp, ctr.data()) &&
               put_i32_arr(g_up, "lx", 1, dp, lx.data()) &&
               put_i32_arr(g_up, "ly", 1, dp, ly.data()) &&
               put_i32_arr(g_up, "lz", 1, dp, lz.data()) &&
               put_f64_arr(g_up, "exponents", 1, dp, data.basis.prim_exponents.data());
        }
        if (g_up >= 0) H5Gclose(g_up);
        if (g_es >= 0) H5Gclose(g_es);
      }

      // 4. /orbitals
      if (ok) {
        const int32_t nmo = static_cast<int32_t>(data.n_mo);
        const int32_t np = static_cast<int32_t>(data.basis.n_prims);
        const hsize_t d_no[1] = {static_cast<hsize_t>(nmo)};
        const hsize_t d_mc[2] = {static_cast<hsize_t>(nmo), static_cast<hsize_t>(np)};
        ok = put_i32_scalar(g_orb, "mo_count", nmo) &&
             put_f64_arr(g_orb, "occupations", 1, d_no, data.mo_occ.data()) &&
             put_f64_arr(g_orb, "prim_coeffs_re", 2, d_mc, data.mo_prim_re.data());
        if (ok && data.mo_prim_im.size() == static_cast<size_t>(nmo) * static_cast<size_t>(np)) {
          ok = put_f64_arr(g_orb, "prim_coeffs_im", 2, d_mc, data.mo_prim_im.data());
        }
        if (ok && static_cast<int32_t>(data.mo_spin.size()) == nmo) {
          constexpr size_t kStride = 16u;
          std::vector<char> sbuf(static_cast<size_t>(nmo) * kStride, '\0');
          for (int32_t im = 0; im < nmo; ++im) {
            std::snprintf(sbuf.data() + static_cast<size_t>(im) * kStride, kStride, "%s",
                          data.mo_spin[static_cast<size_t>(im)].c_str());
          }
          ok = put_str_arr(g_orb, "spin_types", static_cast<size_t>(nmo), kStride, sbuf.data());
        }
        if (ok && static_cast<int32_t>(data.mo_energy.size()) == nmo) {
          ok = put_f64_arr(g_orb, "energies_hartree", 1, d_no, data.mo_energy.data());
        }
      }

      // 5. /rdm (empty group for single-determinant HF/DFT/PZ-SIC)
      // 6. /fields
      if (ok) {
        const hsize_t d3[1] = {3};
        ok = put_i32_scalar(g_fld, "has_ext_field_frame", data.has_ext_field ? 1 : 0) &&
             put_f64_arr(g_fld, "ext_efield_au", 1, d3, data.ext_efield) &&
             put_f64_arr(g_fld, "ext_bfield_au", 1, d3, data.ext_bfield) &&
             put_i32_scalar(g_fld, "london_giao", 0);
      }

      // 7. /multicomponent (empty group for electronic SCF)
      // 8. /integrals
      if (ok) {
        if (data.n_ao > 0 &&
            data.S_ao.n_rows == static_cast<arma::uword>(data.n_ao) &&
            data.T_ao.n_rows == static_cast<arma::uword>(data.n_ao) &&
            data.V_ao.n_rows == static_cast<arma::uword>(data.n_ao) &&
            data.Hcore_ao.n_rows == static_cast<arma::uword>(data.n_ao)) {
          const int32_t nao = static_cast<int32_t>(data.n_ao);
          ok = put_i32_scalar(g_int, "has_integrals", 1) &&
               put_str_scalar(g_int, "basis_space", "contracted_ao") &&
               put_i32_scalar(g_int, "n_basis", nao) &&
               put_str_scalar(g_int, "eri_notation", "chemist_pq_rs") &&
               put_str_scalar(g_int, "provider", "ERKALE") &&
               put_f64_scalar(g_int, "core_energy_hartree", data.e_nuc_rep);
          hid_t g_1e = ok ? group_create(g_int, "one_electron") : -1;
          if (g_1e < 0) {
            ok = false;
          } else {
            const hsize_t d2[2] = {static_cast<hsize_t>(nao), static_cast<hsize_t>(nao)};
            const auto s_rm = arma_mat_to_row_major(data.S_ao);
            const auto t_rm = arma_mat_to_row_major(data.T_ao);
            const auto v_rm = arma_mat_to_row_major(data.V_ao);
            const auto h_rm = arma_mat_to_row_major(data.Hcore_ao);
            ok = put_f64_arr(g_1e, "overlap", 2, d2, s_rm.data()) &&
                 put_f64_arr(g_1e, "kinetic", 2, d2, t_rm.data()) &&
                 put_f64_arr(g_1e, "nuclear_attraction", 2, d2, v_rm.data()) &&
                 put_f64_arr(g_1e, "core_hamiltonian", 2, d2, h_rm.data());
            if (ok && data.Fock_ao.n_rows == static_cast<arma::uword>(nao) &&
                data.Fock_ao.n_cols == static_cast<arma::uword>(nao)) {
              const auto f_rm = arma_mat_to_row_major(data.Fock_ao);
              ok = put_f64_arr(g_1e, "fock", 2, d2, f_rm.data());
            }
            if (ok && data.dip_ao.size() == 3 &&
                data.dip_ao[0].n_rows == static_cast<arma::uword>(nao)) {
              const double org[3] = {0.0, 0.0, 0.0};
              const hsize_t d_org[1] = {3};
              const hsize_t d_dip[3] = {3, static_cast<hsize_t>(nao), static_cast<hsize_t>(nao)};
              std::vector<double> dip_rm(3u * static_cast<size_t>(nao) * static_cast<size_t>(nao));
              const size_t n2 = static_cast<size_t>(nao) * static_cast<size_t>(nao);
              for (size_t c = 0; c < 3; ++c) {
                const auto dc = arma_mat_to_row_major(data.dip_ao[c]);
                std::memcpy(dip_rm.data() + c * n2, dc.data(), n2 * sizeof(double));
              }
              ok = put_f64_arr(g_1e, "multipole_origin_bohr", 1, d_org, org) &&
                   put_f64_arr(g_1e, "dipole", 3, d_dip, dip_rm.data());
            }
            H5Gclose(g_1e);
          }
        } else {
          ok = put_i32_scalar(g_int, "has_integrals", 0);
        }
      }

      // 9. /approx_density
      if (ok)
        ok = put_i32_attr(g_approx, "present", 0);

      // 10. /aim
      if (ok) {
        ok = put_str_scalar(g_aim, "status", "pending") &&
             put_i32_scalar(g_aim, "has_topology", 0) &&
             put_i32_scalar(g_aim, "has_basins", 0) &&
             put_i32_scalar(g_aim, "has_iqa", 0);
      }

      // 11. /metadata
      if (ok) {
        ok = put_str_scalar(g_meta, "producer", "ERKALE") &&
             put_str_scalar(g_meta, "format_version", "1.0.0") &&
             put_str_scalar(g_meta, "wfx_source_tag", "AIM-WFX-3.0  ERKALE") &&
             put_str_scalar(g_meta, "molecule_title", data.title);
      }

      // 12. /trajectory & 13. /response (empty groups)
      // 14. /wfx_passthrough
      if (ok && !raw_wfx.empty()) {
        const hsize_t d_raw[1] = {static_cast<hsize_t>(raw_wfx.size())};
        ok = put_u8_arr(g_pass, "raw_wfx_text", 1, d_raw,
                        reinterpret_cast<const uint8_t *>(raw_wfx.data()));
      }

      if (g_pass   >= 0) H5Gclose(g_pass);
      if (g_resp   >= 0) H5Gclose(g_resp);
      if (g_traj   >= 0) H5Gclose(g_traj);
      if (g_meta   >= 0) H5Gclose(g_meta);
      if (g_aim    >= 0) H5Gclose(g_aim);
      if (g_approx >= 0) H5Gclose(g_approx);
      if (g_int    >= 0) H5Gclose(g_int);
      if (g_mc     >= 0) H5Gclose(g_mc);
      if (g_fld    >= 0) H5Gclose(g_fld);
      if (g_rdm    >= 0) H5Gclose(g_rdm);
      if (g_orb    >= 0) H5Gclose(g_orb);
      if (g_bas    >= 0) H5Gclose(g_bas);
      if (g_sys    >= 0) H5Gclose(g_sys);
      if (g_geom   >= 0) H5Gclose(g_geom);

      H5Fclose(fid);
    }

    (void)H5Eset_auto2(H5E_DEFAULT, old_func, old_client);
  }

  if (!ok || std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
    std::remove(tmp_path.c_str());
    throw std::runtime_error("aim_h5: failed to write canonical aimh5 file \"" + out_path + "\": " + std::strerror(errno));
  }
}

void export_checkpoint_to_h5(
    const std::string & chk_path,
    const std::string & out_h5_path,
    const Settings * settings_opt,
    const std::string & title_opt) {
  const AimWfxData data = build_aim_wfx_data_from_checkpoint(chk_path, settings_opt, title_opt);
  write_aim_h5(out_h5_path, data);
}

} // namespace erkale_aim
