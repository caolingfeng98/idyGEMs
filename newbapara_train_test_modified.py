# -*- coding: utf-8 -*-

@#贝叶斯参数优化脚本（训练/测试拆分版）


from __future__ import annotations

import re
import warnings
from pathlib import Path
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tellurium as te

try:
    from skopt import Optimizer
    from skopt.space import Real
except ImportError as exc:
    raise ImportError(
        "未检测到 scikit-optimize。请先安装：pip install scikit-optimize"
    ) from exc

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

MODEL_TEXT = r"""
model feedback()
  // Reactions:
  vGLT: -> GLCi;                                    p_GLT_VmGLT * (f_GLCo-GLCi / p_GLT_KeqGLT) / (p_GLT_KmGLTGLCo * (1+f_GLCo/p_GLT_KmGLTGLCo+GLCi / p_GLT_KmGLTGLCi + 0.91 * f_GLCo * GLCi / (p_GLT_KmGLTGLCi * p_GLT_KmGLTGLCo))); 
  vGLK: GLCi + ATP -> G6P + ADP;                    p_HXK_ExprsCor * (((p_HXK1_kcat * (f_HXK1+f_HXK2)) / (p_HXK1_Katp * p_HXK1_Kglc) * (ATP * GLCi-((ADP * G6P) / p_HXK1_Keq))) / ((1+ATP / p_HXK1_Katp+ADP / p_HXK1_Kadp) * (1 + GLCi / p_HXK1_Kglc+G6P / p_HXK1_Kg6p + p_T6P_ss / p_HXK1_Kt6p))); 
  vPGI: G6P -> F6P;                                 p_PGI_ExprsCor * ((((p_PGI1_kcat*f_PGI1) / p_PGI1_Kg6p) * (G6P-(F6P / p_PGI1_Keq))) / (1+G6P / p_PGI1_Kg6p+1+F6P / p_PGI1_Kf6p-1)); 
  vPFK: F6P + ATP -> F16BP + ADP;                   p_PFK_ExprsCor * ((p_PFK_kcat * f_PFK * p_PFK_gR * (F6P / p_PFK_Kf6p) * (ATP / p_PFK_Katp) * (1+(F6P / p_PFK_Kf6p)+(ATP / p_PFK_Katp)+p_PFK_gR * ((F6P / p_PFK_Kf6p) * (ATP / p_PFK_Katp)))) / ((1+F6P / p_PFK_Kf6p+ATP / p_PFK_Katp+(p_PFK_gR * (F6P / p_PFK_Kf6p) * (ATP / p_PFK_Katp))) ^ 2 + p_PFK_L * ((1+p_PFK_Ciatp * (ATP / p_PFK_Kiatp)) / (1+ATP / p_PFK_Kiatp)) ^ 2 * ((1+p_PFK_Camp * (AMP / p_PFK_Kamp)) / (1+AMP / p_PFK_Kamp)) ^ 2 * ((1+((p_PFK_Cf26bp*p_PFK_F26BP) / (p_PFK_Kf26bp))+((p_PFK_Cf16bp * F16BP) / (p_PFK_Kf16bp))) / (1+(p_PFK_F26BP / p_PFK_Kf26bp)+(F16BP / p_PFK_Kf16bp))) ^ 2 * (1+p_PFK_Catp * (ATP / p_PFK_Katp)) ^ 2)); 
  vALD: F16BP -> GAP + DHAP;                 p_FBA_ExprsCor * (((p_FBA1_kcat * f_FBA1) / p_FBA1_Kf16bp * (F16BP-(GAP * DHAP) / p_FBA1_Keq)) / (1+F16BP / p_FBA1_Kf16bp+(1+GAP / p_FBA1_KGAP) * (1+DHAP / p_FBA1_Kdhap)-1));
  vTPI: DHAP -> GAP;                          p_TPI_ExprsCor *(((p_TPI1_kcat*f_TPI1) / p_TPI1_Kdhap * (DHAP-GAP / p_TPI1_Keq)) / (1+DHAP / p_TPI1_Kdhap+1+GAP / p_TPI1_KGAP-1));
  vGAPDH: GAP+ NAD + PHOS -> BPG + NADH;    p_GAPDH_ExprsCor * ((((p_TDH1_kcat * (f_TDH1+f_TDH2+f_TDH3)) / (p_TDH1_KGAP * p_TDH1_Knad * p_TDH1_Kpi)) * (GAP * NAD * PHOS-(BPG * NADH) / p_TDH1_Keq)) / ((1+GAP / p_TDH1_KGAP) * (1+NAD / p_TDH1_Knad) * (1+ PHOS / p_TDH1_Kpi)+(1+BPG / p_TDH1_Kglycerate13bp) * (1+NADH / p_TDH1_Knadh)-1));
  vPGK: BPG + ADP -> P3G + ATP;                     p_PGK_ExprsCor * p_PGK_VmPGK * ((p_PGK_KeqPGK * BPG * ADP)-ATP * P3G) / (p_PGK_KmPGKATP*p_PGK_KmPGKP3G * (1+ADP / p_PGK_KmPGKADP + ATP / p_PGK_KmPGKATP) * (1+BPG/p_PGK_KmPGKBPG+P3G/p_PGK_KmPGKP3G));
  vPGM: P3G -> P2G;                                 p_PGM_ExprsCor * ((((p_GPM1_kcat * (f_GPM1+f_GPM2+f_GPM3)) / p_GPM1_K3pg) * (P3G-P2G / p_GPM1_Keq)) / (1+P3G / p_GPM1_K3pg+1+P2G / p_GPM1_K2pg-1));
  vENO: P2G -> PEP;                                 p_ENO_ExprsCor * ((((p_ENO1_kcat * (f_ENO1+f_ENO2)) / p_ENO1_K2pg) * (P2G-PEP / p_ENO1_Keq)) / (1+P2G / p_ENO1_K2pg+1+PEP / p_ENO1_Kpep-1));
  vPYK: PEP + ADP -> PYR + ATP;                     p_PYK_ExprsCor * ((((p_PYK1_kcat * (f_PYK1+f_PYK2)) / (p_PYK1_Kadp * p_PYK1_Kpep) * ADP * PEP) / ((1+ADP / p_PYK1_Kadp) * (1+PEP / p_PYK1_Kpep))) * ((PEP / p_PYK1_Kpep+1) ^ p_PYK1_hill / (p_PYK1_L * ((ATP / p_PYK1_Katp+1) / (F16BP / p_PYK1_Kf16bp+1)) ^ p_PYK1_hill+(PEP / p_PYK1_Kpep+1) ^ p_PYK1_hill)));
  vPDC: PYR -> ACE;                                 p_PDC_ExprsCor * ((p_PDC1_kcat * (f_PDC1) * (PYR / p_PDC1_Kpyr) ^ p_PDC1_hill) / (1+(PYR / p_PDC1_Kpyr) ^ p_PDC1_hill+ PHOS / p_PDC1_Kpi));
  vADH: ACE + NADH -> ETOH + NAD;                   -p_ADH_ExprsCor * (p_ADH_VmADH / (p_ADH_KiADHNAD * p_ADH_KmADHETOH) * (NAD * ETOH-NADH * ACE / p_ADH_KeqADH) / (1+NAD / p_ADH_KiADHNAD+p_ADH_KmADHNAD * ETOH / (p_ADH_KiADHNAD*p_ADH_KmADHETOH)+p_ADH_KmADHNADH * ACE / (p_ADH_KiADHNADH * p_ADH_KmADHACE) + NADH / p_ADH_KiADHNADH+NAD * ETOH / (p_ADH_KiADHNAD * p_ADH_KmADHETOH)+p_ADH_KmADHNADH * NAD * ACE / (p_ADH_KiADHNAD * p_ADH_KiADHNADH * p_ADH_KmADHACE) + p_ADH_KmADHNAD * ETOH * NADH / (p_ADH_KiADHNAD * p_ADH_KmADHETOH * p_ADH_KiADHNADH)+NADH * ACE / (p_ADH_KiADHNADH * p_ADH_KmADHACE) + NAD * ETOH * ACE / (p_ADH_KiADHNAD*p_ADH_KmADHETOH * p_ADH_KiADHACE)+ETOH * NADH * ACE / (p_ADH_KiADHETOH*p_ADH_KiADHNADH*p_ADH_KmADHACE)));
  vG3PDH: NADH + DHAP -> NAD + GLYC3P;              ((((p_GPD1_kcat * f_GPD1) / (p_GPD1_Kdhap * p_GPD1_Knadh)) * (DHAP * NADH-(GLYC3P * NAD) / p_GPD1_Keq)) / ((1+F16BP / p_GPD1_Kf16bp+ATP / p_GPD1_Katp+ADP / p_GPD1_Kadp) * (1+DHAP / p_GPD1_Kdhap+GLYC3P / p_GPD1_Kglyc3p) * (1+NADH / p_GPD1_Knadh+NAD / p_GPD1_Knad))); 
  vHOR2: GLYC3P -> GLYCEROL + PHOS;                 (((p_HOR2_kcat * f_HOR2) / p_HOR2_Kglyc3p * GLYC3P) / ((1+ PHOS / p_HOR2_Kpi) * (1+GLYC3P / p_HOR2_Kglyc3p)));
  vVacPi: -> PHOS;                                  p_vacuolePi_k * (p_vacuolePi_steadyStatePi- PHOS);
  vADK1: 2 ADP -> ATP + AMP;                        p_ADK1_k * ((ADP * ADP)-(AMP * ATP) / p_ADK1_Keq);
  vmitoNADH: NADH -> NAD;                           p_mitoNADHVmax * (NADH / (NADH + p_mitoNADHKm));
  vETOHt: ETOH -> ;                                 p_kETOHtransport*(ETOH-f_ETOH_e);
  vGLYCt: GLYCEROL -> ;                             p_GlycerolTransport * (GLYCEROL-f_GLYCEROL_e); 
  vATPase: ATP -> ADP + PHOS;                       gam_ngam * ATP  /  ADP * adp_atp_ratio;
  vmito: ADP + PHOS -> ATP;                         (-poly_sinkPYR * (PYR / (PYR + km_sinkPYR)) * 3 + p_PDC_ExprsCor * ((p_PDC1_kcat * (f_PDC1) * (PYR / p_PDC1_Kpyr) ^ p_PDC1_hill) / (1+(PYR / p_PDC1_Kpyr) ^ p_PDC1_hill+ PHOS / p_PDC1_Kpi)) * 1)/RQ * 0.95;  
  vsinkG6P: PHOS -> G6P;                            poly_sinkG6P * (G6P / (G6P + km_sinkG6P));
  vsinkF6P: PHOS -> F6P;                            poly_sinkF6P * (F6P / (F6P + km_sinkF6P));
  vsinkGAP: PHOS -> GAP;                     poly_sinkGAP * (GAP / (GAP + km_sinkGAP)); 
  vsinkP3G: PHOS -> P3G;                            poly_sinkP3G * (P3G / (P3G + km_sinkP3G));
  vsinkPEP: PHOS -> PEP;                            poly_sinkPEP * (PEP / (PEP + km_sinkPEP));
  vsinkPYR: -> PYR;                                 poly_sinkPYR * (PYR / (PYR + km_sinkPYR));
  vsinkACE: -> ACE;                                 poly_sinkACE * (ACE / (ACE + km_sinkACE));
  vAmd1: AMP -> IMP;                                0;#海藻糖循环
  vAde1312: IMP -> AMP;                             0;
  vIsn1: IMP -> INO + PHOS;                         0; 
  vPnp1: INO -> HYP;                                0;
  vHpt1: HYP + PHOS -> IMP;                         0;
  vPGM1: G1P -> ;                                   0;
  vTPS1: G1P + ATP -> T6P + ADP + 2 PHOS;           0;
  vTPS2: T6P -> TRE + PHOS;                         0;
  vNTH1: TRE -> ;                                   0;
  
  vZWF: G6P + NADP -> G6L + NADPH;         (eZwf1*Zwf1kcat/(Kg6p*KnadpZWF))*( G6P*NADP/( (1+G6P/Kg6p+G6L/Kg6lZWF)*(1+NADP/KnadpZWF+NADPH/KnadphZWF)));
  vSOL: G6L-> P6G;                        (eSol3*Sol3kcat/Kg6lSOL)*( G6L/( 1+G6L/Kg6lSOL+P6G/Kp6gSOL));
  vGND: P6G + NADP -> Ru5P + NADPH ;      (eGnd*Gndkcat/(Kp6gGND*Knadp))*(P6G*NADP/((1+P6G/Kp6gGND+Ru5P/Kru5pGND)+(1+NADP/Knadp+NADPH/Knadph)));
  vRPE: Ru5P -> X5P ;                     (eRpe1*Rpe1kcat/Kru5pRPE)*(( Ru5P-X5P/KeqRPE)/(1+Ru5P/Kru5pRPE+X5P/Kx5pRPE));
  vRKI: Ru5P -> R5P ;                      (eRki1*Rki1kcat/Kru5pRKI)*(( Ru5P-R5P/KeqRKI)/(1+Ru5P/Kru5pRKI+R5P/Kr5pRKI));
  vTKLEF:X5P + E4P -> GAP + F6P ;          (eTkl1*Tkl1kcatEF/(Kx5pTKL*Ke4p))*(( X5P*E4P-GAP*F6P/KeqTKLEF)/((1+X5P/Kx5pTKL+GAP/Kgap)*(1+E4P/Ke4p+F6P/Kf6p+R5P/Kr5pTKL+S7P/Ks7p)));
  vTAL: GAP + S7P -> F6P + E4P ;           (eTal1*Talkcat/(KgapTAL*Ks7p))*(( GAP*S7P-F6P*E4P/KeqTAL)/( (1+GAP/KgapTAL+F6P/Kf6pTAL)*(1+S7P/Ks7pTAL+E4P/Ke4pTAL)));
  vTKLRS: X5P + R5P -> GAP + S7P  ;         (eTkl1*Tkl1kcatRS/(Kx5pTKL*Kr5pTKL))*(( X5P*R5P-GAP*S7P/KeqTKLRS)/((1+X5P/Kx5pTKL+GAP/Kgap)*(1+E4P/Ke4p+F6P/Kf6p+R5P/Kr5pTKL+S7P/Ks7p)));
  vNADPHoxidase: NADPH -> NADP    ;          k1*NADPH;
  vE4Psink:     E4P ->        ;              k2*E4P;
  vR5Psink:      R5P ->      ;                k3*R5P;
  vG6Psink:       -> G6P    ;                 K4;
  
  vALD2: ACE + NAD -> Acetat + NADH ;                 e2 * KvALD2 * ACE * NAD;
  vACS: Acetat + 2 ATP + CoA -> ACoA + 2 ADP  ;         e2 * KvACS * Acetat * ATP * ATP *CoA;
  vPDH: PYR + NAD + CoA -> ACoA + NADH + CO2   ;      e1 * KvPDH * PYR * NAD * CoA;
  vPYC: PYR + CO2 + ATP -> OAC + ADP ;                 e1 * KvPYC * PYR * ATP;
  vCIT1: ACoA + OAC -> Cit + CoA  ;                   KvCIT1 * ACoA * OAC;
  vACO: Cit -> Isocit ;                               KvACO * Cit;
  vIDH: Isocit + NAD -> AKG + NADH + CO2   ;          KvIDH * Isocit * NAD;
  vKGD: AKG + NAD -> Suc + NADH + CO2    ;            KvKGD * AKG * NAD;
  vSDH: Suc -> Fum ;                                  KvSDH * Suc;
  vFUM: Fum -> Mal   ;                                KvFUM * Fum;
  vMDG2: Mal + NAD -> OAC + NADH  ;                   KvMDH2 * Mal * NAD;
  vCIT2: ACoA -> CicloGlyoxy + CoA    ;               e2 * KvCIT2 * ACoA;
  vIDP: CicloGlyoxy -> AKG  ;                         e2 * KvIDP * CicloGlyoxy;

  
  G6P = 3.345;
  GLCi = 1.4578313253012;
  NAD = 1.56389162561576;
  NADH = 0.0261083743842365;
  ATP = 3.0315; 
  P2G = 0.0705;
  P3G = 0.97;
  PEP = 0.085; 
  PYR = 2.795; 
  GAP = 0.0185; 
  ADP = 0.4825; 
  AMP = 0.093; 
  DHAP = 0.6045; 
  GLYC3P = 0.065; 
  GLYCEROL = 0.1300; 
  ETOH = 48.23; 
  G1P = 0.095;
  TRE = 1.87058823529412;
  # T6P = 0.1000; #！
  PHOS = 10;#！
  IMP = 0.1000; #海藻糖
  INO = 0.1000;#！海藻糖
  HYP = 1.5000; #！海藻糖
  ETOHec = 48.23; 
  GLYCec = 0.130117753487522; 
  NADP = 0.166;
  NADPH = 0.164;
  E4P=0.029;
  G6L=0.1;
  P6G=0.25;
  R5P=0.118;
  Ru5P=0.033;
  S7P=0.082;
  X5P=0.041;
  F6P=0.325;
  ACE = 0.08;
  Acetat = 0.20;
  CoA = 0.30;
  ACoA = 0.10;
  OAC = 0.05;
  Cit = 0.55;
  Isocit = 0.12;
  AKG = 0.20;
  Suc = 0.30;
  Fum = 0.12;
  Mal = 0.25;
  CO2 = 0.05;
  CicloGlyoxy = 0.02;
  
  
  // Variable initialization:
  eGnd=0.335;
  eRki1=0.05;
  eRpe1=0.03;
  eSol3=0.0296;
  eTal1=0.144;
  eTkl1=0.455;
  eZwf1=0.1;
  KvPDH = 142;
  KvALD2 = 26;
  KvACS = 74.6;
  KvCIT1 = 97.8;
  KvCIT2 = 3.59;
  KvACO = 17.1;
  KvIDH = 31.1;
  KvIDP = 16.9;
  KvKGD = 232;
  KvSDH = 24.7;
  KvFUM = 24;
  KvMDH2 = 25.1;
  KvPYC = 23.5;
  e1=1;
  e2=0.01; 
  p_GLT_KeqGLT = 1; 
  p_GLT_KmGLTGLCi = 1.0078; 
  p_GLT_KmGLTGLCo = 1.0078; 
  p_HXK1_Kadp = 0.3492;
  p_HXK1_Katp = 0.0931;
  p_HXK1_Keq = 3.7213e+03;
  p_HXK1_Kg6p = 34.7029;
  p_HXK1_Kglc = 0.3483;
  p_HXK1_Kt6p = 0.0073;
  p_HXK1_kcat = 6.2548;
  p_PFK_Camp = 0.0287;
  p_PFK_Catp = 1.2822;
  p_PFK_Cf16bp = 2.3638;
  p_PFK_Cf26bp = 0.0283;
  p_PFK_Ciatp = 40.3824;
  p_PFK_Kamp = 0.0100;
  p_PFK_Katp = 1.9971;
  p_PFK_Kf16bp = 0.0437;
  p_PFK_Kf26bp = 0.0012;
  p_PFK_Kf6p = 0.0589; 
  p_PFK_Kiatp = 4.9332;
  p_PFK_L = 1.3886;
  p_PFK_gR = 1.8127;
  p_PFK_kcat = 8.7826;
  p_PFK_F26BP = 1e-3;  
  p_PGI1_Keq = 0.9564;
  p_PGI1_Kf6p = 7.2433; 
  p_PGI1_Kg6p = 7.9987; 
  p_PGI1_kcat = 2.3215; 
  p_FBA1_Kdhap = 0.0300;
  p_FBA1_Keq = 0.1223;
  p_FBA1_Kf16bp = 0.6872;
  p_FBA1_KGAP = 3.5582;
  p_FBA1_kcat = 4.4067;
  p_TPI1_Kdhap = 1.2887; 
  p_TPI1_Keq = 0.0515;
  p_TPI1_KGAP = 8.8483;
  p_TPI1_kcat = 16.1694;
  p_GPM1_K2pg = 0.0750;
  p_GPM1_K3pg = 1.4151;
  p_GPM1_Keq = 0.1193;
  p_GPM1_kcat = 11.3652;
  p_ENO1_K2pg = 0.0567;
  p_ENO1_Keq = 4.3589;
  p_ENO1_Kpep = 0.4831;
  p_ENO1_kcat = 3.3018;
  p_PYK1_Kadp = 0.2430;
  p_PYK1_Katp = 9.3000;
  p_PYK1_Kf16bp = 0.1732;
  p_PYK1_Kpep = 0.2810;
  p_PYK1_L = 60000;
  p_PYK1_hill = 4;
  p_PYK1_kcat = 9.3167;
  p_TDH1_Keq = 0.0054;
  p_TDH1_KGAP = 0.5145; 
  p_TDH1_Kglycerate13bp = 0.9076;
  p_TDH1_Knad = 1.1775;
  p_TDH1_Knadh = 0.0419;
  p_TDH1_Kpi = 0.7731;
  p_TDH1_kcat = 78.6422;
  p_PGK_KeqPGK = 3.2348e+03;
  p_PGK_KmPGKADP = 0.2064;
  p_PGK_KmPGKATP = 0.2859;
  p_PGK_KmPGKBPG = 0.0031;
  p_PGK_KmPGKP3G = 0.4759;
  p_PGK_VmPGK = 55.1626;
  p_GPD1_Kadp = 1.1069;
  p_GPD1_Katp = 0.5573;
  p_GPD1_Kdhap = 2.7041;
  p_GPD1_Keq = 1.0266e+04;
  p_GPD1_Kf16bp = 12.7519;
  p_GPD1_Kglyc3p = 3.2278;
  p_GPD1_Knad = 0.6902;
  p_GPD1_Knadh = 0.0322;
  p_GPD1_kcat = 1.7064;
  p_PDC1_Kpi = 9.4294;
  p_PDC1_Kpyr = 12.9680;
  p_PDC1_hill = 0.7242;
  p_PDC1_kcat = 8.3613;
  p_ADH_KeqADH = 6.8487e-05; 
  p_ADH_KiADHACE = 0.6431; 
  p_ADH_KiADHETOH = 59.6935; 
  p_ADH_KiADHNAD = 0.9677; 
  p_ADH_KiADHNADH = 0.0316; 
  p_ADH_KmADHACE = 1.1322; 
  p_ADH_KmADHETOH = 4.8970; 
  p_ADH_KmADHNAD = 0.1534; 
  p_ADH_KmADHNADH = 0.1208; 
  p_ADH_VmADH = 13.2581; 
  p_HOR2_Kglyc3p = 2.5844;
  p_HOR2_Kpi = 2.5491;
  p_HOR2_kcat = 1.2748;
  p_PGM1_Keq = 21.3955;
  p_PGM1_Kg1p = 0.0653;
  p_PGM1_Kg6p = 0.0324;
  p_PGM1_kcat = 8.4574;
  p_TPS1_Kg6p = 4.5359;
  p_TPS1_Kudp_glc = 0.1268;
  p_TPS1_kcat = 9.6164e+03;
  p_TPS1_Kpi = 0.7890;
  p_TPS1_KmF6P = 1.5631;
  p_TPS2_Kt6p = 0.3686;
  p_TPS2_kcat = 28.4097;
  p_TPS2_Kpi = 0.7023;
  p_NTH1_Ktre = 2.1087;
  p_NTH1_kcat = 4.5132;
  p_GlycerolTransport = 0.1001;
  p_kETOHtransport = 0.0328;
  p_mitoNADHKm = 1.0000e-03;
  p_mitoVmax = 1.6034;
  p_mitoADPKm = 0.3394;
  p_mitoPiKm = 0.4568;
  p_ATPaseK = 0.0346;
  p_Amd1_Vmax = 9.8464;
  p_Amd1_K50 = 10.9184;
  p_Amd1_Kpi = 1.6184e+03;
  p_Ade13_Ade12_k = 0.6298;
  p_Isn1_k = 0.3654;
  p_Pnp1_k = 0.0149;
  p_Hpt1_k = 0.0112;
  p_Amd1_Katp = 5000;
  p_ATPase_Katp = 0;
  p_ATPase_ratio = 0.2500;
  p_vacuolePi_k = 0.1699;
  p_vacuolePi_steadyStatePi = 10;
  p_ADK1_k = 77.3163;
  p_ADK1_Keq = 0.2676;
  km_sinkACE = 1e-04;
  km_sinkF6P = 1e-04; 
  km_sinkG6P = 1e-02;
  km_sinkGAP = 5e-04;
  km_sinkP3G = 1e-03;
  km_sinkPEP = 1e-03;
  km_sinkPYR = 1e-03;
  f_GLK1 = 0; 
  f_HXK1 = 1; 
  f_HXK2 = 0; 
  f_PGI1 = 1; 
  f_PFK = 1; 
  f_FBA1 = 1; 
  f_GPD1 = 1; 
  f_GPD2 = 0; 
  f_TDH1 = 1; 
  f_TDH2 = 0; 
  f_TDH3 = 0; 
  f_PGK1 = 0.1320; 
  f_GPM1 = 1; 
  f_GPM2 = 0; 
  f_GPM3 = 0; 
  f_ENO1 = 1; 
  f_ENO2 = 0; 
  f_PYK1 = 1; 
  f_PYK2 = 0; 
  f_PDC1 = 0.5290; 
  f_PDC5 = 0.0059; 
  f_PDC6 = 0.0034; 
  f_ADH1 = 0.0933; 
  f_ADH2 = 0; 
  f_ADH3 = 0.0019; 
  f_ADH4 = 0.0359; 
  f_ADH5 = 0.0023; 
  f_ADH6 = 0.0171; 
  f_ADH7 = 0; 
  f_TPI1 = 1; 
  f_HOR2 = 1; 
  f_RHR2 = 0; 
  f_PGM1 = 1; 
  f_PGM2 = 0; 
  f_PGM3 = 0; 
  f_UGP1 = 3.1000e-04; 
  f_TPS2 = 0.0013; 
  f_NTH1 = 0.0020; 
  f_TPS1 = 0.0014; # 0.00145;  
  f_CO2 = 1; 
  f_GLY = 0.1500; 
  f_Glyc = 0; 
  f_SUCC = 0; 
  f_Trh = 0; 
  f_X = 0; 
  f_GLYCEROL_e = 0; 
  f_ETOH_e = 0; 
  f_TRE_e = 0; 
  Tkl1kcatEF=47.1;
  Tkl1kcatRS=40.5;
  Kx5pTKL=0.67;
  Ke4p=0.946;
  Kr5pTKL=0.235;
  Kgap=0.1;
  Kf6p=1.1;
  Ks7p=0.15;
  KeqTKLEF=10;
  KeqTKLRS=1.2;
  Sol3kcat=10;
  Kg6lSOL=0.8;
  Kp6gSOL=0.1;
  Rpe1kcat=4020;
  Kru5pRPE=5.97;
  Kx5pRPE=7.7;
  KeqRPE=1.4;
  Rki1kcat=335;
  Kru5pRKI=2.47;
  Kr5pRKI=5.7;
  KeqRKI=4;
  Talkcat=0.694;
  KgapTAL=0.272;
  Ks7pTAL=0.786;
  Kf6pTAL=1.44;
  Ke4pTAL=0.362;
  KeqTAL=1.05;
  Zwf1kcat=189;
  Kg6p=0.042;
  KnadphZWF=0.045;
  KnadpZWF=0.017;
  Kg6lZWF=0.1;
  Gndkcat=28;
  Kp6gGND=0.062;
  Knadp=0.094;
  Kru5pGND=0.1;
  Knadph=0.055;
  UDP_GLC = 0.07; 
  
  



   #不同稀释速率会有差异
  k1=0.01;
  k2=0.01;
  k3=0.01;
  K4=0.001;
  p_GLT_VmGLT =13.3566;
  p_HXK_ExprsCor = 0.3639;
  p_PGI_ExprsCor = 0.994;
  p_PFK_ExprsCor = 1.0686;
  p_FBA_ExprsCor = 1.2799;
  p_TPI_ExprsCor = 1.3668;
  p_GAPDH_ExprsCor = 1.1195;
  p_PGK_ExprsCor = 0.487;
  p_PGM_ExprsCor = 1.5264;
  p_ENO_ExprsCor = 1.6722;
  p_PYK_ExprsCor = 2.0238;
  p_PDC_ExprsCor = 2.2674;
  p_ADH_ExprsCor  = 0.3737;
  f_GLCo   = 1.44;  
  poly_sinkACE =-0.162977488253125;
  poly_sinkF6P = 0.08071701228125;
  poly_sinkG6P = -0.240166225;
  poly_sinkGAP = 0.048312822192187;
  poly_sinkP3G = -0.03991725;
  poly_sinkPEP = -0.03019825;
  poly_sinkPYR = -0.412421276562492;
  p_mitoNADHVmax= 0.7965; 
  RQ  = 2.8; 
  gam_ngam  = 3.0139;  
  adp_atp_ratio = 0.1592;  
  p_T6P_ss = 0.015;  





end
"""


TRAIN_FLUXES = [
    "vCIT1", "vACO", "vALD", "vZWF", "vPGI", "vGAPDH", "vGLK",
    "vTPI",  "vPGM", "vPYK", "vSDH", "vTKLRS", "vTAL", "vTKLEF"
]

TEST_FLUXES = [
    "vFUM", "vPFK", "vPDC" , "vGND"
]

TARGET_FLUXES = TRAIN_FLUXES + TEST_FLUXES

MANUAL_PARAM_INCLUDE = []  

PPP_PARAMS = {
    "eGnd", "eRki1", "eRpe1", "eSol3", "eTal1", "eTkl1", "eZwf1",
    "Tkl1kcatEF", "Tkl1kcatRS", "Kx5pTKL", "Ke4p", "Kr5pTKL", "Kgap", "Kf6p",
    "Ks7p", "KeqTKLEF", "KeqTKLRS", "Sol3kcat", "Kg6lSOL", "Kp6gSOL",
    "Rpe1kcat", "Kru5pRPE", "Kx5pRPE", "KeqRPE",
    "Rki1kcat", "Kru5pRKI", "Kr5pRKI", "KeqRKI",
    "Talkcat", "KgapTAL", "Ks7pTAL", "Kf6pTAL", "Ke4pTAL", "KeqTAL",
    "Zwf1kcat", "Kg6p", "KnadphZWF", "KnadpZWF", "Kg6lZWF",
    "Gndkcat", "Kp6gGND", "Knadp", "Kru5pGND", "Knadph",
    "k1", "k2", "k3", "K4"
}

TCA_PARAMS = {
    "KvPDH", "KvALD2", "KvACS", "KvCIT1", "KvCIT2", "KvACO", "KvIDH", "KvIDP",
    "KvKGD", "KvSDH", "KvFUM", "KvMDH2", "KvPYC", "e1", "e2"
}

PPP_TCA_PARAMS = PPP_PARAMS | TCA_PARAMS

ABS_LOWER = 1e-3
ABS_UPPER = 1e3
SCALE_LOWER = 0.1
SCALE_UPPER = 10.0

N_CALLS = 2000
N_INITIAL_POINTS = 40
RANDOM_STATE = 42
BASE_ESTIMATOR = "ET"
ACQ_FUNC = "EI"

SIM_START = 0
SIM_END = 200
SIM_POINTS_FLUX = 2001
SIM_POINTS_PLOT = 201
STEADY_TAIL_FRACTION = 0.20
USE_ABS_FLUX = False
PENALTY_LOSS = 1e20
REL_ERR_EPS = 1e-6

PPP_FLUXES = {"vZWF", "vGND", "vTKLRS", "vTAL", "vTKLEF"}
TCA_FLUXES = {"vCIT1", "vACO", "vFUM", "vSDH"}
EMP_FLUXES = {"vALD", "vPGI", "vGAPDH", "vGLK", "vPFK", "vPGM", "vPYK", "vTPI", "vPDC"}

OUTPUT_DIR = Path("bayes_opt_results")
EXPERIMENTAL_FLUX_CSV = Path("experimental_fluxes0.355.csv")



def build_model():
    return te.loada(MODEL_TEXT)


def extract_variable_initialization_parameters(model_text: str) -> OrderedDict[str, float]:
    pattern = r"// Variable initialization:(.*?)\nend\s*$"
    match = re.search(pattern, model_text, flags=re.S | re.M)
    if not match:
        raise ValueError("未能在模型文本中找到 // Variable initialization: 参数块。")

    block = match.group(1)
    pairs = re.findall(
        r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*;",
        block,
        flags=re.M | re.I,
    )
    if not pairs:
        raise ValueError("// Variable initialization: 参数块解析失败。")

    params = OrderedDict()
    for name, value in pairs:
        params[name] = float(value)
    return params


def create_experimental_flux_template(csv_path: Path) -> None:
    df = pd.DataFrame({
        "reaction": TARGET_FLUXES,
        "experimental_flux": [np.nan] * len(TARGET_FLUXES),
    })
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")


def load_experimental_fluxes(csv_path: Path) -> OrderedDict[str, float]:
    if not csv_path.exists():
        create_experimental_flux_template(csv_path)
        raise FileNotFoundError(
            f"未找到 {csv_path}。已自动生成模板文件，请先填入 {len(TARGET_FLUXES)} 个真实实验稳态通量后重新运行。"
        )

    df = pd.read_csv(csv_path)
    required_cols = {"reaction", "experimental_flux"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"{csv_path} 必须包含两列：reaction, experimental_flux")

    exp_flux = OrderedDict()
    for rxn in TARGET_FLUXES:
        row = df.loc[df["reaction"] == rxn, "experimental_flux"]
        if row.empty or pd.isna(row.iloc[0]):
            raise ValueError(f"实验通量缺失：{rxn}，请在 {csv_path} 中补齐。")
        exp_flux[rxn] = float(row.iloc[0])
    return exp_flux


def get_parameter_selection(all_params: OrderedDict[str, float]):
    if MANUAL_PARAM_INCLUDE:
        missing = [p for p in MANUAL_PARAM_INCLUDE if p not in all_params]
        if missing:
            raise ValueError(f"以下手动指定参数不在 Variable initialization 中：{missing}")
        candidate_names = list(MANUAL_PARAM_INCLUDE)
    else:
        candidate_names = list(all_params.keys())

    optimizable = OrderedDict((name, all_params[name]) for name in candidate_names)
    return optimizable


def get_parameter_group(param_name: str) -> str:
    if param_name in PPP_PARAMS:
        return "PPP"
    if param_name in TCA_PARAMS:
        return "TCA"
    return "EMP_or_other"


def build_search_space(base_params: OrderedDict[str, float]):
    param_specs = []
    dimensions = []

    for name, base_value in base_params.items():
        group = get_parameter_group(name)

        if group in {"PPP", "TCA"}:
            spec = {
                "name": name,
                "group": group,
                "mode": "absolute",
                "base_value": float(base_value),
                "lower": ABS_LOWER,
                "upper": ABS_UPPER,
            }
            dim = Real(ABS_LOWER, ABS_UPPER, prior="log-uniform", name=name)
        else:
            if float(base_value) == 0.0:
                spec = {
                    "name": name,
                    "group": group,
                    "mode": "absolute_from_zero_fallback",
                    "base_value": float(base_value),
                    "lower": ABS_LOWER,
                    "upper": ABS_UPPER,
                }
                dim = Real(ABS_LOWER, ABS_UPPER, prior="log-uniform", name=name)
            else:
                spec = {
                    "name": name,
                    "group": group,
                    "mode": "scale",
                    "base_value": float(base_value),
                    "lower": SCALE_LOWER,
                    "upper": SCALE_UPPER,
                }
                dim = Real(SCALE_LOWER, SCALE_UPPER, prior="log-uniform", name=name)

        param_specs.append(spec)
        dimensions.append(dim)

    return param_specs, dimensions


def apply_candidate_parameters(rr, param_specs, candidate_values):
    for spec, value in zip(param_specs, candidate_values):
        if spec["mode"] in {"absolute", "absolute_from_zero_fallback"}:
            rr[spec["name"]] = float(value)
        else:
            rr[spec["name"]] = float(spec["base_value"] * value)


def decode_candidate_to_param_values(param_specs, candidate_values) -> OrderedDict[str, float]:
    out = OrderedDict()
    for spec, value in zip(param_specs, candidate_values):
        if spec["mode"] in {"absolute", "absolute_from_zero_fallback"}:
            out[spec["name"]] = float(value)
        else:
            out[spec["name"]] = float(spec["base_value"] * value)
    return out


def simulate_flux_timeseries(rr, flux_names):
    selections = ["time"] + list(flux_names)
    sim = rr.simulate(SIM_START, SIM_END, SIM_POINTS_FLUX, selections=selections)
    return pd.DataFrame(sim, columns=sim.colnames)


def calculate_stable_fluxes(flux_df: pd.DataFrame, flux_names):
    tail_n = max(5, int(len(flux_df) * STEADY_TAIL_FRACTION))
    stable = flux_df[list(flux_names)].tail(tail_n).mean()
    if USE_ABS_FLUX:
        stable = stable.abs()
    return stable


def get_reaction_pathway(rxn: str) -> str:
    if rxn in PPP_FLUXES:
        return "PPP"
    if rxn in TCA_FLUXES:
        return "TCA"
    if rxn in EMP_FLUXES:
        return "EMP"
    return "OTHER"


def calculate_relative_abs_loss(pred_flux: pd.Series, exp_flux: OrderedDict[str, float]) -> float:
    if pred_flux is None:
        return PENALTY_LOSS

    errs = []
    for rxn, exp_val in exp_flux.items():
        pred_val = float(pred_flux[rxn])
        if not np.isfinite(pred_val):
            return PENALTY_LOSS

        exp_used = abs(exp_val) if USE_ABS_FLUX else exp_val
        pred_used = abs(pred_val) if USE_ABS_FLUX else pred_val
        rel_abs_err = abs(pred_used - exp_used) / max(abs(exp_used), REL_ERR_EPS)
        errs.append(rel_abs_err)

    if not errs:
        return PENALTY_LOSS
    return float(np.mean(errs))


def objective(candidate_values, param_specs, train_exp_flux):
    try:
        rr = build_model()
        apply_candidate_parameters(rr, param_specs, candidate_values)
        flux_df = simulate_flux_timeseries(rr, TARGET_FLUXES)
        stable_flux = calculate_stable_fluxes(flux_df, TARGET_FLUXES)

        loss = calculate_relative_abs_loss(stable_flux, train_exp_flux)
        if not np.isfinite(loss):
            loss = PENALTY_LOSS

        return loss, stable_flux
    except Exception as exc:
        print(f"[WARN] 本次仿真失败，返回惩罚值。错误信息: {exc}")
        return PENALTY_LOSS, pd.Series({k: np.nan for k in TARGET_FLUXES})


def run_bayesian_optimization(base_params, train_exp_flux):
    param_specs, dimensions = build_search_space(base_params)

    optimizer = Optimizer(
        dimensions=dimensions,
        base_estimator=BASE_ESTIMATOR,
        acq_func=ACQ_FUNC,
        n_initial_points=N_INITIAL_POINTS,
        random_state=RANDOM_STATE,
    )

    history = []
    best_loss = np.inf
    best_candidate = None
    best_stable_flux = None

    for i in range(1, N_CALLS + 1):
        x = optimizer.ask()
        loss, stable_flux = objective(x, param_specs, train_exp_flux)
        optimizer.tell(x, loss)

        if loss < best_loss:
            best_loss = loss
            best_candidate = list(x)
            best_stable_flux = stable_flux.copy()

        history.append({
            "iteration": i,
            "train_loss": loss,
            "best_train_loss_so_far": best_loss,
        })
        print(f"Iteration {i:>4d} / {N_CALLS} | train_loss = {loss:.8g} | best = {best_loss:.8g}")

    history_df = pd.DataFrame(history)
    best_param_values = decode_candidate_to_param_values(param_specs, best_candidate)
    return best_candidate, best_param_values, best_stable_flux, history_df, param_specs


def make_flux_comparison_table(pred_flux: pd.Series, exp_flux: OrderedDict[str, float]):
    rows = []
    for rxn in TARGET_FLUXES:
        exp_val = float(exp_flux[rxn])
        pred_val = float(pred_flux[rxn])
        abs_error = abs(pred_val - exp_val)
        relative_error = abs(pred_val - exp_val) / max(abs(exp_val), REL_ERR_EPS)
        split = "train" if rxn in TRAIN_FLUXES else "test"

        rows.append({
            "split": split,
            "reaction": rxn,
            "pathway": get_reaction_pathway(rxn),
            "experimental_flux": exp_val,
            "predicted_stable_flux": pred_val,
            "abs_error": abs_error,
            "relative_error": relative_error,
        })

    return pd.DataFrame(rows)


def make_flux_summary_table(flux_cmp_df: pd.DataFrame):
    rows = []
    for split_name, sub_df in flux_cmp_df.groupby("split", sort=False):
        rows.append({
            "split": split_name,
            "n_reactions": int(len(sub_df)),
            "mean_relative_error": float(sub_df["relative_error"].mean()),
            "median_relative_error": float(sub_df["relative_error"].median()),
            "max_relative_error": float(sub_df["relative_error"].max()),
            "mean_abs_error": float(sub_df["abs_error"].mean()),
        })

    all_df = flux_cmp_df.copy()
    rows.append({
        "split": "all",
        "n_reactions": int(len(all_df)),
        "mean_relative_error": float(all_df["relative_error"].mean()),
        "median_relative_error": float(all_df["relative_error"].median()),
        "max_relative_error": float(all_df["relative_error"].max()),
        "mean_abs_error": float(all_df["abs_error"].mean()),
    })
    return pd.DataFrame(rows)


def plot_loss_curve(history_df: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["iteration"], history_df["train_loss"], label="Current train loss")
    plt.plot(history_df["iteration"], history_df["best_train_loss_so_far"], label="Best train loss so far")
    plt.xlabel("Iteration")
    plt.ylabel("Mean relative absolute error")
    plt.title("Bayesian parameter optimization loss curve (train set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_flux_comparison(flux_cmp_df: pd.DataFrame, output_path: Path):
    ordered = flux_cmp_df.copy().reset_index(drop=True)
    plt.figure(figsize=(13, 5))
    x = np.arange(len(ordered))
    width = 0.38
    plt.bar(x - width / 2, ordered["experimental_flux"], width=width, label="Experimental")
    plt.bar(x + width / 2, ordered["predicted_stable_flux"], width=width, label="Predicted")
    plt.xticks(x, ordered["reaction"] + " (" + ordered["split"] + ")", rotation=45, ha="right")
    plt.ylabel("Flux")
    plt.title("Stable flux comparison after optimization")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def simulate_with_best_parameters(best_param_values: OrderedDict[str, float]):
    rr = build_model()
    for name, value in best_param_values.items():
        rr[name] = float(value)

    flux_df = simulate_flux_timeseries(rr, TARGET_FLUXES)
    stable_flux = calculate_stable_fluxes(flux_df, TARGET_FLUXES)

    result = rr.simulate(SIM_START, SIM_END, SIM_POINTS_PLOT)
    result_df = pd.DataFrame(result, columns=result.colnames)
    return rr, flux_df, stable_flux, result_df


def plot_concentration_result(result_df: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(12, 8))
    time_col = result_df.columns[0]
    for col in result_df.columns[1:]:
        plt.plot(result_df[time_col], result_df[col], linewidth=1, label=col)
    plt.xlabel("time(s)", fontsize=14)
    plt.ylabel("concentrations(mM)", fontsize=14)
    plt.title("Simulation result after optimization: r.simulate(0, 200, 201)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_outputs(
    history_df: pd.DataFrame,
    best_param_values: OrderedDict[str, float],
    flux_cmp_df: pd.DataFrame,
    flux_summary_df: pd.DataFrame,
    flux_df: pd.DataFrame,
    result_df: pd.DataFrame,
    param_specs,
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


    params_path = OUTPUT_DIR / "optimized_parameters.csv"
    flux_cmp_path = OUTPUT_DIR / "steady_flux_comparison_train_test.csv"
    flux_summary_path = OUTPUT_DIR / "steady_flux_summary.csv"
    flux_train_path = OUTPUT_DIR / "steady_flux_comparison_train.csv"
    flux_test_path = OUTPUT_DIR / "steady_flux_comparison_test.csv"
    flux_ts_path = OUTPUT_DIR / "optimized_flux_timeseries.csv"
    result_path = OUTPUT_DIR / "optimized_result_0_200_201.csv"
    param_mode_path = OUTPUT_DIR / "parameter_search_modes.csv"


    pd.DataFrame(param_specs).to_csv(param_mode_path, index=False, encoding="utf-8-sig")
    flux_cmp_df.to_csv(flux_cmp_path, index=False, encoding="utf-8-sig")
    flux_summary_df.to_csv(flux_summary_path, index=False, encoding="utf-8-sig")
    flux_cmp_df.loc[flux_cmp_df["split"] == "train"].to_csv(flux_train_path, index=False, encoding="utf-8-sig")
    flux_cmp_df.loc[flux_cmp_df["split"] == "test"].to_csv(flux_test_path, index=False, encoding="utf-8-sig")
    flux_df.to_csv(flux_ts_path, index=False, encoding="utf-8-sig")
    result_df.to_csv(result_path, index=False, encoding="utf-8-sig")

    plot_loss_curve(history_df, OUTPUT_DIR / "loss_curve.png")
    plot_flux_comparison(flux_cmp_df, OUTPUT_DIR / "stable_flux_comparison.png")
    plot_concentration_result(result_df, OUTPUT_DIR / "optimized_simulation_0_200_201.png")


def main():
    print("=" * 80)
    print("开始执行：贝叶斯参数优化 + 稳态通量拟合（训练/测试拆分版）")
    print("=" * 80)

    all_variable_init_params = extract_variable_initialization_parameters(MODEL_TEXT)
    optimizable_params = get_parameter_selection(all_variable_init_params)
    exp_flux = load_experimental_fluxes(EXPERIMENTAL_FLUX_CSV)

    train_exp_flux = OrderedDict((rxn, exp_flux[rxn]) for rxn in TRAIN_FLUXES)
    test_exp_flux = OrderedDict((rxn, exp_flux[rxn]) for rxn in TEST_FLUXES)

    print(f"Variable initialization 中解析到参数总数：{len(all_variable_init_params)}")
    print(f"其中参与优化的参数数：{len(optimizable_params)}")
    print(f"训练反应数：{len(TRAIN_FLUXES)}")
    print(f"测试反应数：{len(TEST_FLUXES)}")

    n_ppp_tca = sum(1 for p in optimizable_params if p in PPP_TCA_PARAMS)
    n_zero_fallback = sum(1 for p, v in optimizable_params.items() if p not in PPP_TCA_PARAMS and float(v) == 0.0)
    n_scaled = len(optimizable_params) - n_ppp_tca - n_zero_fallback

    print(f"PPP/TCA 参数（绝对值范围）数：{n_ppp_tca}")
    print(f"EMP/其他参数（0.1~10 倍缩放）数：{n_scaled}")
    print(f"初始值为 0、采用绝对值回退范围的参数数：{n_zero_fallback}")
    print(f"PPP/TCA 绝对值范围：[{ABS_LOWER}, {ABS_UPPER}]")
    print(f"EMP/其他参数缩放范围：[{SCALE_LOWER}, {SCALE_UPPER}] × 初始值")

    if BASE_ESTIMATOR == "GP" and len(optimizable_params) > 25:
        raise ValueError(
            "当前维度过高，不建议用 GP。请改用 BASE_ESTIMATOR = 'ET' 或减少待优化参数数量。"
        )

    best_candidate, best_param_values, best_stable_flux, history_df, param_specs = run_bayesian_optimization(
        optimizable_params, train_exp_flux
    )

    rr, flux_df, stable_flux, result_df = simulate_with_best_parameters(best_param_values)
    flux_cmp_df = make_flux_comparison_table(stable_flux, exp_flux)
    flux_summary_df = make_flux_summary_table(flux_cmp_df)

    save_outputs(
        best_param_values=best_param_values,
        flux_cmp_df=flux_cmp_df,
        flux_summary_df=flux_summary_df,
        flux_df=flux_df,
        result_df=result_df,
        param_specs=param_specs,
    )

    train_loss_final = calculate_relative_abs_loss(stable_flux, train_exp_flux)
    test_loss_final = calculate_relative_abs_loss(stable_flux, test_exp_flux)

    print("\n优化完成。")
    print(f"最终训练集 mean relative absolute error = {train_loss_final:.8g}")
    print(f"最终测试集 mean relative absolute error = {test_loss_final:.8g}")
    print("结果文件已输出到：", OUTPUT_DIR.resolve())

    print("\n前 20 个优化后参数：")
    print(pd.DataFrame({
        "parameter": list(best_param_values.keys())[:20],
        "optimized_value": list(best_param_values.values())[:20],
    }).to_string(index=False))

    print("\n训练集稳态通量对比：")
    print(flux_cmp_df.loc[flux_cmp_df["split"] == "train"].to_string(index=False))

    print("\n测试集稳态通量对比：")
    print(flux_cmp_df.loc[flux_cmp_df["split"] == "test"].to_string(index=False))

    print("\n误差汇总：")
    print(flux_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
