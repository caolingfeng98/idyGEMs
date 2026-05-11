#D=0.51
# -*- coding = utf-8 -*-
import tellurium as te
import roadrunner
import antimony
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tempfile
import cobra
from cobra.io import load_model
import scipy.io as sio

r = te.loada('''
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

  
  G6P = 2.91445166220785;
  GLCi = 0.214269199643174;
  NAD = 1.57945179352787;
  NADH = 0.0105482064721303;
  ATP = 3.57006129622344; 
  P2G = 0.354601573979854;
  P3G = 3.15509792637485;
  PEP = 1.36049114778989; 
  PYR = 0.441666240520022; 
  GAP = 0.0109216664141672; 
  ADP = 0.951939609879118; 
  AMP = 0.285246329225592;  
  DHAP = 0.181016251422083; 
  GLYC3P = 0.0346083320708359; 
  GLYCEROL = 0.0884333282833436; 
  ETOH = 0; 
  G1P = 0.165236685829684;
  TRE = 53.9714925356112;
  # T6P = 0.1000; 
  PHOS = 10;
  IMP = 0.1000; 
  INO = 0.1000;
  HYP = 1.5000; 
  ETOHec = 0; 
  GLYCec = 0.089334711479508;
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
  NAD = 1.80;
  NADH = 0.20;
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
  p_GLT_VmGLT =8.1327;
  p_HXK_ExprsCor = 0.944605001031458;
  p_PGI_ExprsCor = 0.999575336045691;
  p_PFK_ExprsCor = 0.999283306415071;
  p_FBA_ExprsCor = 0.975188203085937;
  p_TPI_ExprsCor = 0.970054728313674;
  p_GAPDH_ExprsCor = 0.902862012110607;
  p_PGK_ExprsCor = 0.925557198662664;
  p_PGM_ExprsCor = 0.922604007251302;
  p_ENO_ExprsCor = 0.90448782788058;
  p_PYK_ExprsCor = 0.975094740571603;
  p_PDC_ExprsCor = 0.935952849508484;
  p_ADH_ExprsCor  = 0.929241188429299;
  f_GLCo   = 0.19;  
  poly_sinkACE =-0.0395720396833092;
  poly_sinkF6P = 0.0280023632386167;
  poly_sinkG6P = -0.0923856654672;
  poly_sinkGAP = 0.0148099773298311;
  poly_sinkP3G = -0.0091933044;
  poly_sinkPEP = -0.0089675588;
  poly_sinkPYR = -0.184872871051221;
  p_mitoNADHVmax= 0.275838345205356; 
  RQ  = 1.04033607636364; # RQ = 1.04;
  gam_ngam  = 1.08060072364139;  # gam_ngam = 0.9306;
  adp_atp_ratio = 0.266645172419342;  # adp_atp_ratio = 0.2707;
  p_T6P_ss = 0.104382279057179;  # p_GLT_VmGLT = 8.1327;


end''')


result = r.simulate(0, 200, 201)
print(result)
plt.xlabel('time(s)',fontsize=14)
plt.ylabel('concentrations(mM)',fontsize=14)
plt.xticks(fontsize=12)  # 设置 x 轴刻度字体大小
plt.yticks(fontsize=12)  # 设置 y 轴刻度字体大小
r.plot(result)
plt.figure()
