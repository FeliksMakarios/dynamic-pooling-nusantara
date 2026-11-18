# Fase A: contoh segmentasi

Dibuat oleh `python -m tokaudit.examples`. Tanda `·` adalah batas token.
Spasi yang menempel di awal token ditampilkan sebagai `_`.
Kalimat dikutip dari NusaX-MT (CC-BY-SA 4.0, Winata et al., EACL 2023).

## Kalimat `train-016`

### ind (Indonesia)

> Untuk memastikannya ibu bisa datang ke kantor cab bank mandiri tersebut pada hari dan jam kerja untuk penukaran uang.

```text
GPT-2   [ 40] Unt·uk·_mem·ast·ik·ann·ya·_ib·u·_b·isa·_dat·ang·_ke·_k·ant·or·_cab·_bank·_mand·iri·_ter·se·but·_p·ada·_h·ari·_dan·_jam·_ker·ja·_unt·uk·_pen·uk·aran·_u·ang·.
Llama 3 [ 33] Unt·uk·_mem·ast·ik·annya·_ib·u·_bisa·_dat·ang·_ke·_k·antor·_cab·_bank·_mand·iri·_tersebut·_pada·_hari·_dan·_jam·_ker·ja·_untuk·_p·enu·k·aran·_u·ang·.
Qwen3.5 [ 25] Untuk·_mem·ast·ik·annya·_ibu·_bisa·_datang·_ke·_kantor·_cab·_bank·_mandiri·_tersebut·_pada·_hari·_dan·_jam·_kerja·_untuk·_penu·k·aran·_uang·.
Gemma 4 [ 25] Untuk·_mem·ast·ikannya·_ibu·_bisa·_datang·_ke·_kantor·_cab·_bank·_mand·iri·_tersebut·_pada·_hari·_dan·_jam·_kerja·_untuk·_pen·uk·aran·_uang·.
XLM-R   [ 22] _Untuk·_memastikan·nya·_ibu·_bisa·_datang·_ke·_kantor·_cab·_bank·_mandiri·_tersebut·_pada·_hari·_dan·_jam·_kerja·_untuk·_penu·karan·_uang·.
```

### bbc (Batak Toba)

> Laho mamastihon sa inang boi ro tu kantor cabang bank mandiri na i ditikki ari dohot jam karejo laho manukkar hepeng.

```text
GPT-2   [ 44] L·aho·_m·am·ast·ih·on·_sa·_in·ang·_bo·i·_ro·_tu·_k·ant·or·_cab·ang·_bank·_mand·iri·_na·_i·_d·it·ik·ki·_a·ri·_do·hot·_jam·_k·are·jo·_l·aho·_man·uk·kar·_hep·eng·.
Llama 3 [ 40] L·aho·_mam·ast·ih·on·_sa·_in·ang·_bo·i·_ro·_tu·_k·antor·_cab·ang·_bank·_mand·iri·_na·_i·_dit·ikki·_a·ri·_do·hot·_jam·_k·are·jo·_la·ho·_man·uk·kar·_he·peng·.
Qwen3.5 [ 37] L·aho·_mam·ast·ih·on·_sa·_in·ang·_bo·i·_ro·_tu·_kantor·_cabang·_bank·_mandiri·_na·_i·_dit·ikki·_a·ri·_do·hot·_jam·_k·are·jo·_la·ho·_man·uk·kar·_he·peng·.
Gemma 4 [ 36] L·aho·_mam·ast·ih·on·_sa·_in·ang·_bo·i·_ro·_tu·_kantor·_cabang·_bank·_mand·iri·_na·_i·_dit·ikki·_ari·_do·hot·_jam·_kare·jo·_la·ho·_man·uk·kar·_he·peng·.
XLM-R   [ 34] _La·ho·_mama·sti·hon·_sa·_in·ang·_bo·i·_ro·_tu·_kantor·_·cabang·_bank·_mandiri·_na·_i·_dit·ikki·_ari·_do·hot·_jam·_kare·jo·_la·ho·_manu·kkar·_he·peng·.
```

### jav (Jawa)

> Kanggo njamin ibu isa teka marang kantor cab bank mandiri kasebut ing dina lan jam kerja kanggo ijol dhuwit.

```text
GPT-2   [ 40] K·ang·go·_n·jamin·_ib·u·_is·a·_te·ka·_mar·ang·_k·ant·or·_cab·_bank·_mand·iri·_k·ase·but·_ing·_d·ina·_lan·_jam·_ker·ja·_k·ang·go·_i·j·ol·_d·hu·wit·.
Llama 3 [ 36] K·ang·go·_n·jamin·_ib·u·_isa·_te·ka·_mar·ang·_k·antor·_cab·_bank·_mand·iri·_k·ase·but·_ing·_d·ina·_lan·_jam·_ker·ja·_kang·go·_ij·ol·_d·hu·wit·.
Qwen3.5 [ 31] K·ang·go·_n·jamin·_ibu·_isa·_te·ka·_mar·ang·_kantor·_cab·_bank·_mandiri·_k·ase·but·_ing·_dina·_lan·_jam·_kerja·_kang·go·_ij·ol·_d·hu·wit·.
Gemma 4 [ 30] Kang·go·_nj·amin·_ibu·_isa·_te·ka·_mar·ang·_kantor·_cab·_bank·_mand·iri·_k·ase·but·_ing·_dina·_lan·_jam·_kerja·_kanggo·_ij·ol·_d·hu·wit·.
XLM-R   [ 28] _Kang·go·_·nja·min·_ibu·_isa·_te·ka·_marang·_kantor·_cab·_bank·_mandiri·_kas·e·but·_ing·_dina·_lan·_jam·_kerja·_kanggo·_i·jol·_dhu·wit·.
```

### eng (Inggris)

> To clarify, you may come to the corresponding branch office of Mandiri Bank during working hours in workdays to make a cash exchange.

```text
GPT-2   [ 27] To·_clarify·,·_you·_may·_come·_to·_the·_corresponding·_branch·_office·_of·_Mand·iri·_Bank·_during·_working·_hours·_in·_work·days·_to·_make·_a·_cash·_exchange·.
Llama 3 [ 27] To·_clarify·,·_you·_may·_come·_to·_the·_corresponding·_branch·_office·_of·_Mand·iri·_Bank·_during·_working·_hours·_in·_work·days·_to·_make·_a·_cash·_exchange·.
Qwen3.5 [ 26] To·_clarify·,·_you·_may·_come·_to·_the·_corresponding·_branch·_office·_of·_Mandiri·_Bank·_during·_working·_hours·_in·_work·days·_to·_make·_a·_cash·_exchange·.
Gemma 4 [ 27] To·_clarify·,·_you·_may·_come·_to·_the·_corresponding·_branch·_office·_of·_Mand·iri·_Bank·_during·_working·_hours·_in·_work·days·_to·_make·_a·_cash·_exchange·.
XLM-R   [ 31] _To·_clar·ify·,·_you·_may·_come·_to·_the·_correspond·ing·_bran·ch·_office·_of·_Man·diri·_Bank·_during·_working·_hours·_in·_work·day·s·_to·_make·_a·_cash·_exchange·.
```

## Kalimat `train-026`

### ind (Indonesia)

> Kotor banget dan tidak di hiraukan oleh pelayan restoran. Mengecewakan sekali pelayanannya!

```text
GPT-2   [ 34] K·otor·_bang·et·_dan·_tid·ak·_di·_h·ir·au·kan·_o·le·h·_pel·ayan·_rest·oran·.·_M·enge·ce·w·ak·an·_se·k·ali·_pel·ayan·ann·ya·!
Llama 3 [ 30] K·otor·_ban·get·_dan·_tidak·_di·_h·ir·au·kan·_oleh·_p·elay·an·_rest·oran·.·_M·enge·ce·w·akan·_sek·ali·_p·elay·an·annya·!
Qwen3.5 [ 25] K·otor·_banget·_dan·_tidak·_di·_hir·au·kan·_oleh·_p·elay·an·_restoran·.·_Menge·ce·w·akan·_sekali·_p·elay·an·annya·!
Gemma 4 [ 23] K·otor·_banget·_dan·_tidak·_di·_hir·au·kan·_oleh·_pel·ayan·_restoran·.·_Menge·ce·w·akan·_sekali·_pel·ayan·annya·!
XLM-R   [ 22] _Ko·tor·_banget·_dan·_tidak·_di·_·hira·ukan·_oleh·_pe·layan·_restoran·.·_Menge·ce·wa·kan·_sekali·_pelayanan·nya·!
```

### bbc (Batak Toba)

> Rotak hian jala dang dipardulihon parkarejo ni restoran. Mengecewahon hian do pelayanan na

```text
GPT-2   [ 32] Rot·ak·_h·ian·_j·ala·_d·ang·_dip·ard·ul·ih·on·_park·are·jo·_ni·_rest·oran·.·_M·enge·ce·w·ahon·_h·ian·_do·_pel·ayan·an·_na
Llama 3 [ 32] Rot·ak·_h·ian·_j·ala·_dang·_dip·ard·ul·ih·on·_park·are·jo·_ni·_rest·oran·.·_M·enge·ce·w·ah·on·_h·ian·_do·_p·elay·anan·_na
Qwen3.5 [ 27] Rot·ak·_h·ian·_j·ala·_dang·_dip·ard·ul·ih·on·_park·are·jo·_ni·_restoran·.·_Menge·ce·wah·on·_h·ian·_do·_pelayanan·_na
Gemma 4 [ 27] Rot·ak·_h·ian·_j·ala·_dang·_dip·ard·ul·ih·on·_park·are·jo·_ni·_restoran·.·_Menge·ce·wah·on·_h·ian·_do·_pelayanan·_na
XLM-R   [ 28] _Ro·tak·_hi·an·_ja·la·_dan·g·_di·par·du·li·hon·_park·are·jo·_ni·_restoran·.·_Menge·ce·wah·on·_hi·an·_do·_pelayanan·_na
```

### jav (Jawa)

> Reget banget lan ora digatekake karo pelayan restoran. Nguciwakake tenan pelayanane!

```text
GPT-2   [ 30] Re·get·_bang·et·_lan·_or·a·_dig·ate·k·ake·_k·aro·_pel·ayan·_rest·oran·.·_N·gu·ci·w·ak·ake·_ten·an·_pel·ayan·ane·!
Llama 3 [ 30] Re·get·_ban·get·_lan·_ora·_dig·ate·k·ake·_k·aro·_p·elay·an·_rest·oran·.·_Ng·uc·iw·ak·ake·_ten·an·_p·elay·an·ane·!
Qwen3.5 [ 28] Re·get·_banget·_lan·_ora·_dig·ate·k·ake·_k·aro·_p·elay·an·_restoran·.·_Ng·uc·iw·ak·ake·_ten·an·_p·elay·an·ane·!
Gemma 4 [ 24] Re·get·_banget·_lan·_ora·_dig·atek·ake·_karo·_pel·ayan·_restoran·.·_N·gu·ci·wak·ake·_ten·an·_pel·ayan·ane·!
XLM-R   [ 22] _Reg·et·_banget·_lan·_ora·_di·gate·kake·_karo·_pe·layan·_restoran·.·_Ngu·ci·wa·kake·_ten·an·_pelayanan·e·!
```

### eng (Inggris)

> The place was so dirty and I was ignored by the servers. The service was so disappointing

```text
GPT-2   [ 18] The·_place·_was·_so·_dirty·_and·_I·_was·_ignored·_by·_the·_servers·.·_The·_service·_was·_so·_disappointing
Llama 3 [ 18] The·_place·_was·_so·_dirty·_and·_I·_was·_ignored·_by·_the·_servers·.·_The·_service·_was·_so·_disappointing
Qwen3.5 [ 18] The·_place·_was·_so·_dirty·_and·_I·_was·_ignored·_by·_the·_servers·.·_The·_service·_was·_so·_disappointing
Gemma 4 [ 18] The·_place·_was·_so·_dirty·_and·_I·_was·_ignored·_by·_the·_servers·.·_The·_service·_was·_so·_disappointing
XLM-R   [ 23] _The·_place·_was·_so·_dir·ty·_and·_I·_was·_ignore·d·_by·_the·_server·s·.·_The·_service·_was·_so·_dis·appoint·ing
```
