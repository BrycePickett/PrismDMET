"""Per-fragment embedding Hamiltonian builder."""

import numpy as np
from pyscf import ao2mo


class FragmentBuilder:

    _NEEDS_DM_METHODS = frozenset({'CC', 'MP2', 'EOM-CC', 'CASSCF', 'NEVPT2', 'QD-NEVPT2'})

    def __init__(self, ints, helper, fragments, method, num_bath_orbs, NI_hack, umat, bath_tol,
                 fragment_methods=None):
        self._ints      = ints
        self._helper    = helper
        self._fragments = fragments
        self._method    = method
        self._num_bath_orbs = num_bath_orbs
        self._NI_hack   = NI_hack
        self._umat      = umat
        self._bath_tol  = bath_tol
        self._fragment_methods = fragment_methods or {}

    @staticmethod
    def _fragment_is_rhf(fragment_mask):
        # A negative orbital mask flags a fragment to be solved at RHF regardless of the global method.
        return np.sum(fragment_mask) < 0

    def build(self, counter, one_rdm, chempot_imp):
        fragment_mask = self._fragments[counter]
        flag_rhf     = (self._fragment_is_rhf(fragment_mask)
                        or self._fragment_methods.get(counter) == 'RHF')
        impurity_orbs = np.abs(fragment_mask)
        num_imp_orbs   = int(np.sum(impurity_orbs))
        bath_request = num_imp_orbs if self._num_bath_orbs is None else self._num_bath_orbs[counter]

        numBathOrbs, loc_2_dmet, core_1rdm_dmet = self._helper.constructbath(
            one_rdm, impurity_orbs, bath_request, threshold=self._bath_tol)

        # Loose core-occupation cutoff when the bath is auto-sized, tight when fixed.
        core_cutoff = 0.01 if self._num_bath_orbs is None else 0.5
        for idx in range(len(core_1rdm_dmet)):
            occ = core_1rdm_dmet[idx]
            if occ < core_cutoff:
                core_1rdm_dmet[idx] = 0.0
            elif occ > 2.0 - core_cutoff:
                core_1rdm_dmet[idx] = 2.0
            else:
                raise RuntimeError(
                    f"fragment_builder.build: fragment {counter}, environment orbital {idx} "
                    f"has occupation {occ:.6f}, which is neither near 0 nor 2 "
                    f"(cutoff={core_cutoff}). The bath size may be too small."
                )

        norb_in_imp  = num_imp_orbs + numBathOrbs
        nelec_in_imp = int(round(self._ints.Nelec - np.sum(core_1rdm_dmet)))
        core_1rdm_loc = np.dot(
            np.dot(loc_2_dmet, np.diag(core_1rdm_dmet)), loc_2_dmet.T)

        assert norb_in_imp <= self._ints.Norbs, (
            f"fragment_builder: norb_in_imp={norb_in_imp} exceeds Norbs={self._ints.Norbs}")

        dmet_oei  = self._ints.dmet_oei( loc_2_dmet, norb_in_imp)
        dmet_fock = self._ints.dmet_fock(loc_2_dmet, norb_in_imp, core_1rdm_loc)
        # DFT-in-DFT solvers work in the AO basis and never read the embedding ERI; skip the norb^4 build to avoid OOM at large shells.
        skip_tei = (not flag_rhf) and (not self._NI_hack) and self._method in ('RKS', 'UKS', 'ROKS')
        dmet_tei  = None if skip_tei else self._ints.dmet_tei(loc_2_dmet, norb_in_imp)

        if self._NI_hack:
            # dmet_tei is eightfold-packed; unpack to zero individual elements below.
            dmet_tei = ao2mo.restore(1, dmet_tei, norb_in_imp)
            dmet_tei[:, :, :, num_imp_orbs:] = 0.0
            dmet_tei[:, :, num_imp_orbs:, :] = 0.0
            dmet_tei[:, num_imp_orbs:, :, :] = 0.0
            dmet_tei[num_imp_orbs:, :, :, :] = 0.0
            umat_rotated = np.dot(np.dot(loc_2_dmet.T, self._umat), loc_2_dmet)
            umat_rotated[:num_imp_orbs, :num_imp_orbs] = 0.0
            dmet_oei  += umat_rotated[:norb_in_imp, :norb_in_imp]
            dmet_fock  = np.array(dmet_oei, copy=True)

        needs_dm   = flag_rhf or self._method in self._NEEDS_DM_METHODS
        dm_guess_rhf = None
        if needs_dm:
            dm_guess_rhf = self._ints.dmet_init_guess_rhf(
                loc_2_dmet, norb_in_imp, nelec_in_imp // 2,
                num_imp_orbs, chempot_imp)

        method_key = 'flag_rhf' if flag_rhf else self._method

        return {
            'counter'       : counter,
            'flag_rhf'      : flag_rhf,
            'impurity_orbs'  : impurity_orbs,
            'num_imp_orbs'    : num_imp_orbs,
            'norb_in_imp'   : norb_in_imp,
            'nelec_in_imp'  : nelec_in_imp,
            'loc_2_dmet'      : loc_2_dmet,
            'core_1rdm_loc'  : core_1rdm_loc,
            'core_1rdm_dmet' : core_1rdm_dmet,
            'dmet_oei'       : dmet_oei,
            'dmet_fock'      : dmet_fock,
            'dmet_tei'       : dmet_tei,
            'dm_guess_rhf'    : dm_guess_rhf,
            'method_key'    : method_key,
        }

    def build_symmetry_bath(self, counter, one_rdm, sym_parent):
        impurity_orbs = np.abs(self._fragments[counter])
        num_imp_orbs   = int(np.sum(impurity_orbs))
        bath_request = num_imp_orbs if self._num_bath_orbs is None else self._num_bath_orbs[counter]
        numBathOrbs, loc_2_dmet, _ = self._helper.constructbath(
            one_rdm, impurity_orbs, bath_request, threshold=self._bath_tol)
        norb_in_imp = num_imp_orbs + numBathOrbs
        return {
            'counter'      : counter,
            'sym_parent'   : sym_parent,
            'impurity_orbs' : impurity_orbs,
            'norb_in_imp'  : norb_in_imp,
            'loc_2_dmet'     : loc_2_dmet,
        }
