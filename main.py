import sys
import os
sys.path.append(os.getcwd() + '/..')
sys.path.append('lib')

from pathlib import Path
import json
import numpy as np
import pandas as pd
from StarOfSlots import StarOfSlots as SS
from matplotlib import cm
from matplotlib.ticker import LinearLocator
import matplotlib.pyplot as plt

# 진공의 투자율
mu_0 = 4 * np.pi * 1e-7


def load_input(file):
    file_path = Path() / os.getcwd() / file
    file_path.touch()
    if not os.access(file_path, os.F_OK):
        return False

    with open(file_path, encoding="UTF8") as f:
        input_data = json.load(f)

    return input_data

def slotted_motor_analysis(variables):
    # ---------------------------------------------------
    # Step. 1 Read input data
    N_poles = int(variables["N_poles"]["value"])
    N_slots = int(variables["N_slots"]["value"])

    # ---------------------------------------------------
    D_so    = float(variables["D_so"]["value"])
    L_stk   = float(variables["L_stk"]["value"])
    T_can   = float(variables["T_can"]["value"])
    g_org   = float(variables["g"]["value"])
    g       = g_org + T_can

    # ---------------------------------------------------
    PC      = float(variables["PC"]["value"])
    alpha_m = float(variables["alpha_m"]["value"])
    alpha_s = float(variables["alpha_slot"]["value"])
    zeta    = float(variables["zeta"]["value"])

    # ---------------------------------------------------
    B_r     = float(variables["B_r"]["value"])
    mu_r    = float(variables["mu_r"]["value"])
    K_r     = float(variables["K_r"]["value"])
    K_ls    = float(variables["K_ls"]["value"])

    # ---------------------------------------------------
    B_sy   = float(variables["B_sy"]["value"])
    K_sf   = float(variables["K_sf"]["value"])
    J_c    = float(variables["J_c"]["value"])
    V_dc   = float(variables["V_dc"]["value"])
    RPM    = float(variables["RPM"]["value"])

    Windings = SS(N_poles, N_slots)
    bWinding, layout, yq, k_wd, k_wp = Windings.calculate(2)
    K_w = k_wd*k_wp
    if not bWinding:
        print("Impossible combination of Poles and Slots")
        return False

    #print("{}-Pole, {}-Slot Motor with Coil Throw: {} --> Winding Factor: {}".format(N_poles, N_slots, yq, K_w))

    # limitation of noload phase voltage: 80% of maximum phase voltage (SVPWM)
    E_0 = V_dc / np.sqrt(3) * 0.8

    # ---------------------------------------------------
    # Step 2. Dimensioning
    # 형상치수 결정
    iter = 1
    D_g = D_so / 2
    K_c = 1
    while True:
        D_ro = D_g - g
        T_m = PC * g
        W_m = alpha_m * (D_ro/2 - 2/3*T_m) * 2*np.pi / N_poles

        k_sy1 = (mu_r*K_r*K_c*N_poles) / (np.pi*alpha_m)
        k_sy2 = (g*W_m) / (T_m*D_ro)
        k_sy3 = (B_r / B_sy)
        W_sy = 1/2 * (K_ls*W_m / (1 + k_sy1*k_sy2)) * k_sy3

        d_s = zeta * np.pi * D_g / N_poles
        W_t = (1-alpha_s) * np.pi * (D_g + 2*g + d_s) / N_slots

        # 고정자 내경에서의 슬롯폭(슈는 없다고 가정)
        W_s = np.pi * (D_g + g) / N_slots - W_t
        if W_s < 0:
            print("Invalid motor dimensions!")
            return False

        # 새로운 공극직경 계산
        D_g_new = D_so - 2*(W_sy + d_s) - g

        # 오차율 계산
        err = abs((D_g - D_g_new) / D_g) * 100
        #print('Iteration {0}, error: {1:.2f}%, D_g: {2}[mm]'.format(iter, err, D_g))
        if err < 0.1: break
        if iter > 100: return False

        # 카터계수 업데이트
        K_c = (W_s + W_t) / (W_t + 4*g / np.pi * np.log(1+(np.pi*W_s)/(4*g)))

        # 공극직경 업데이트
        D_g = D_g + (D_g_new - D_g)*0.1
        iter = iter + 1

    #print("Carter coefficient: {}".format(K_c))
    #print("Airgap Diameter: {0}[mm]".format(D_g))

    # ---------------------------------------------------
    # Step 3. Design winding
    B_g = K_ls / (1 + mu_r*K_r*K_c * g/T_m) * B_r
    B_g1 = 4/np.pi * B_g * np.sin(np.pi/2 * alpha_m)
    phi_g1 = 2*D_g*L_stk/N_poles * B_g1 * 1e-6
    #print("Airgap flux density(flat-top, fundamental): {0}[T], {1}[T]; phi_g: {2}[Wb]".format(B_g, B_g1, phi_g1))

    omega_e = np.pi*RPM/60*N_poles
    N_ph_init = round(E_0 / (K_w * phi_g1 * omega_e))
    N_c = round(3*N_ph_init / N_slots)
    if N_c < 1:
        print("Impossible winding design: invalid coil turns! ({})".format(N_ph_init))
        return False

    N_ph = int(N_c * N_slots / 3)
    #print("Series number of turn per phase (per coil): {0} ({1})".format(N_ph, N_c))

    # ---------------------------------------------------
    # Step 4. Calculate output
    R_sm = D_so/2 - W_sy - d_s/2
    A_s = alpha_s * R_sm * 2*np.pi/N_slots * d_s
    I_coil = K_sf * A_s * N_slots / (6*N_ph) * J_c

    # 저항 구하기
    rho = 1.7241*1e-5
    beta = 4.3*1e-3
    tau_c = R_sm * 2*np.pi / N_slots * yq
    MLT = 2*L_stk + tau_c
    A_coil = I_coil / J_c
    R_dc = rho * J_c / I_coil * N_ph * (2*L_stk + tau_c)
    P_copper = I_coil*I_coil / 2 * R_dc * 3

    # 부무하 역기전력
    V_0 = K_w * N_ph * phi_g1 * omega_e

    # 출력
    Power = 3/2 * V_0 * I_coil
    omega_m = omega_e / N_poles * 2

    # 토크 (철손 고려 안됨)
    Torque = Power / omega_m
    #print("Torque: {}, Current: {}, P_c:{}, D_g: {}, zeta: {}".format(Torque, I_coil, P_copper, D_g, zeta))

    # ---------------------------------------------------
    # Step 5. Report results
    result = {
        "basic": {
            "N_poles": N_poles,
            "N_slots": N_slots
        },
        "constraints": {
            "J_c": J_c,
            "K_sf": K_sf,
            "PC": PC
        },
        "dimension": {
            "D_so": D_so,
            "D_si": D_g + g,
            "W_sy": W_sy,
            "W_t": W_t,
            "d_s": d_s,
            "D_g": D_g,
            "D_ro": D_ro,
            "T_m": T_m,
            "g": g_org,
            "T_can": T_can,
            "L_stk": L_stk
        },
        "winding": {
            "N_coil": N_c,
            "N_ph": N_ph,
            "Throw": yq,
            "K_wd": k_wd,
            "K_wp": k_wp,
            "K_d": K_w,
            "MLT": MLT,
            "A_coil": A_coil
        },
        "power": {
            "I_ph": I_coil,
            "RPM": RPM,
            "V_0": V_0,
            "R_a": R_dc,
            "P_copper": P_copper,
            "Power": Power,
            "Torque": Torque
        },
        "magnetic": {
            "alpha_m": alpha_m,
            "B_r": B_r,
            "mu_r": mu_r
        }
    }

    return result

def cal_material_volume_slotted(result):
    D_so = result["dimension"]["D_so"]
    D_si = result["dimension"]["D_si"]
    W_sy = result["dimension"]["W_sy"]
    W_t = result["dimension"]["W_t"]
    d_s = result["dimension"]["d_s"]
    D_g = result["dimension"]["D_g"]
    D_ro = result["dimension"]["D_ro"]
    T_m = result["dimension"]["T_m"]
    g = result["dimension"]["g"]
    T_can = result["dimension"]["T_can"]
    L_stk = result["dimension"]["L_stk"]

    D_ry = D_ro - 2*T_m
    D_ri = D_ry - 2*W_sy

    N_poles = result["basic"]["N_poles"]
    N_slots = result["basic"]["N_slots"]
    alpha_m = result["magnetic"]["alpha_m"]

    A_coil = result["winding"]["A_coil"]
    MLT = result["winding"]["MLT"]
    N_ph = result["winding"]["N_ph"]

    vYoke1 = np.pi * (D_so**2 - (D_so-2*W_sy)**2)/4 * L_stk
    vTeeth = d_s * W_t * N_slots * L_stk
    vYoke2 = np.pi * (D_ry**2 - D_ri**2)/4 * L_stk
    vCore = vYoke1 + vYoke2 + vTeeth

    vMagnet = np.pi * (D_ro**2 - D_ry**2)/4 * alpha_m * L_stk

    vCopper = 3 * A_coil * MLT * N_ph

    return vCore, vCopper, vMagnet

def generate_slotless_info_from_slotted_motor(result, T_w, T_m):
    dimension = result["dimension"]
    D_so    = dimension["D_so"]
    W_sy    = dimension["W_sy"]
    g       = dimension["g"]
    L_stk   = dimension["L_stk"]

    basic   = result["basic"]
    N_poles = basic["N_poles"]

    constrains = result["constraints"]
    PC      = constrains["PC"]
    K_sf    = constrains["K_sf"]
    J_c     = constrains["J_c"]

    magnetic = result["magnetic"]
    alpha_m = magnetic["alpha_m"]
    B_r     = magnetic["B_r"]
    mu_r    = magnetic["mu_r"]

    power = result["power"]
    I_ph    = power["I_ph"]
    Torque  = power["Torque"]
    RPM     = power["RPM"]

    info = {
        "R_so": D_so/2,
        "R_s": D_so/2 - W_sy,
        "T_w": T_w,
        "g": g,
        "R_m": D_so/2 - W_sy - T_w - g,
        "R_r": D_so/2 - W_sy - T_w - g - T_m,
        "R_i": D_so/2 - W_sy - T_w - g - T_m - W_sy,
        "L_stk": L_stk,
        "N_poles": N_poles,
        "alpha_m": alpha_m,
        "B_r": B_r,
        "mu_r1": 3000,
        "mu_r2": mu_r,
        "mu_r3": 1,
        "mu_r4": 3000,
        "K_sf": K_sf,
        "J_c": J_c,
        "I_ph": I_ph,
        "PC": PC,
        "Torque": Torque,
        "RPM": RPM
    }
    #print(info)
    return info

def slotless_motor_analysis(info):
    N_poles = info["N_poles"]
    p = N_poles/2
    R_s = info["R_s"]
    T_w = info["T_w"]
    R_w = R_s - T_w/2
    L_stk= info["L_stk"]
    K_sf = info["K_sf"]
    J_c = info["J_c"]
    I_c = info["I_ph"]
    RPM = info["RPM"]

    # -------------------------------
    n = 1
    alpha = n * p - 1
    beta = n * p + 1

    XX = cal_coefficient_for_slotless_motor(info, n)
    D3 = XX[4]
    E3 = XX[5]

    # -------------------------------
    N_ph = (np.pi * K_sf * J_c * (2 * R_s * T_w - T_w ** 2)) / (6 * I_c)
    n_block = 0.4112
    K_lambda = L_stk*N_ph / ((2*R_s*T_w - T_w**2)*n_block) * np.sin(n*np.pi/2) * np.sin(n*np.pi/6) / (n*p)

    a1 = np.power(R_s, 2+n*p)/(2+n*p)
    a2 = np.power(R_s-T_w, 2+n*p)/(2+n*p)
    if n*p == 1:
        b1 = R_s
        b2 = R_s-T_w
    elif n*p == 2:
        b1 = np.log(R_s)
        b2 = np.log(R_s-T_w)
    else:
        b1 = np.power(R_s, 2-n*p)/(2-n*p)
        b2 = np.power(R_s-T_w, 2-n*p)/(2-n*p)
    lambda_a = (p*np.pi*K_lambda) * (D3*(a1-a2)+E3*(b1-b2))

    T = 3/2 * p * lambda_a * I_c * 1e-6
    return T


def cal_coefficient_for_slotless_motor(info, n):
    R_i     = info["R_i"]
    R_r     = info["R_r"]
    R_m     = info["R_m"]
    R_s     = info["R_s"]
    R_so    = info["R_so"]
    N_poles = info["N_poles"]
    p       = N_poles / 2
    alpha_m = info["alpha_m"]
    B_r     = info["B_r"]
    mu_r1   = info["mu_r1"]
    mu_r2   = info["mu_r2"]
    mu_r3   = info["mu_r3"]
    mu_r4   = info["mu_r4"]

    # -------------------------------
    # 자속축이 x축에 정렬된 상태를 가정
    k1n = (n * p + 1) * alpha_m * np.pi / (2 * p)
    k2n = (n * p - 1) * alpha_m * np.pi / (2 * p)
    M_1n = np.sin(k1n) / k1n
    M_2n = np.sin(k2n) / k2n

    H_crn = B_r / (mu_0 * mu_r2) * alpha_m * (M_1n + M_2n)
    H_ctn = B_r / (mu_0 * mu_r2) * alpha_m * (M_1n - M_2n)

    # -------------------------------
    alpha = n * p - 1
    beta = n * p + 1

    # -------------------------------
    C_11 = np.power(R_i, alpha + beta)
    C_12 = 1

    C_21 = np.power(R_r, alpha)
    C_22 = np.power(R_r, -beta)
    C_23 = -np.power(R_r, alpha)
    C_24 = -np.power(R_r, -beta)

    C_31 = mu_r2 * np.power(R_r, alpha)
    C_32 = -mu_r2 * np.power(R_r, -beta)
    C_33 = -mu_r1 * np.power(R_r, alpha)
    C_34 = mu_r1 * np.power(R_r, -beta)

    C_43 = np.power(R_m, alpha)
    C_44 = np.power(R_m, -beta)
    C_45 = -np.power(R_m, alpha)
    C_46 = -np.power(R_m, -beta)

    C_53 = mu_r3 * np.power(R_m, alpha)
    C_54 = -mu_r3 * np.power(R_m, -beta)
    C_55 = -mu_r2 * np.power(R_m, alpha)
    C_56 = mu_r2 * np.power(R_m, -beta)

    C_65 = np.power(R_s, alpha)
    C_66 = np.power(R_s, -beta)
    C_67 = -np.power(R_s, alpha)
    C_68 = -np.power(R_s, -beta)

    C_75 = mu_r4 * np.power(R_s, alpha)
    C_76 = -mu_r4 * np.power(R_s, -beta)
    C_77 = -mu_r3 * np.power(R_s, alpha)
    C_78 = mu_r3 * np.power(R_s, -beta)

    C_87 = np.power(R_so, alpha + beta)
    C_88 = 1

    F_2 = -mu_0 * mu_r2 * (H_ctn + n * p * H_crn) / (1 - np.power(n * p, 2))
    F_3 = -mu_0 * mu_r1 * mu_r2 * (H_crn + n * p * H_ctn) / (1 - np.power(n * p, 2))
    F_4 = mu_0 * mu_r2 * (H_ctn + n * p * H_crn) / (1 - np.power(n * p, 2))
    F_5 = mu_0 * mu_r2 * mu_r3 * (H_crn + n * p * H_ctn) / (1 - np.power(n * p, 2))

    CC = np.array([[C_11, C_12, 0, 0, 0, 0, 0, 0],
                   [C_21, C_22, C_23, C_24, 0, 0, 0, 0],
                   [C_31, C_32, C_33, C_34, 0, 0, 0, 0],
                   [0, 0, C_43, C_44, C_45, C_46, 0, 0],
                   [0, 0, C_53, C_54, C_55, C_56, 0, 0],
                   [0, 0, 0, 0, C_65, C_66, C_67, C_68],
                   [0, 0, 0, 0, C_75, C_76, C_77, C_78],
                   [0, 0, 0, 0, 0, 0, C_87, C_88]])
    FF = np.array([0, F_2, F_3, F_4, F_5, 0, 0, 0])

    iCC = np.linalg.inv(CC)
    XX = np.matmul(iCC, FF)

    return XX


def cal_material_volume_slotless(info):
    R_i = info["R_i"]
    R_r = info["R_r"]
    R_m = info["R_m"]
    R_s = info["R_s"]
    R_so = info["R_so"]
    g = info["g"]
    L_stk = info["L_stk"]
    N_poles = info["N_poles"]
    alpha_m = info["alpha_m"]
    K_sf = info["K_sf"]

    vYoke1 = np.pi * (R_so ** 2 - R_s ** 2) * L_stk
    vYoke2 = np.pi * (R_r ** 2 - R_i ** 2) * L_stk
    vCore = vYoke1 + vYoke2
    vMagnet = np.pi * (R_m ** 2 - R_r ** 2) * alpha_m * L_stk

    tau_s = np.pi * (R_s - T_w / 2) / N_poles
    vCopper = np.pi * (R_s ** 2 - (R_m + g) ** 2) * K_sf * (L_stk + tau_s)

    return vCore, vCopper, vMagnet

def plot_surface(x, y, z, xlabel='', ylabel='', zlabel=''):
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_zlabel(zlabel)

    surf = ax.plot_surface(x, y, z, cmap=cm.coolwarm, linewidth=0, antialiased=True)
    plt.show()

if __name__ == '__main__':
    input_data = load_input("input.json")

    sweep   = input_data["sweep"]
    v_name  = sweep["name"]
    v_from  = sweep["from"]
    v_to    = sweep["to"]
    v_count = sweep["count"]

    sweep_index      = np.arange(v_count + 1)
    sweep_value      = v_from + (v_to - v_from)/v_count * sweep_index
    sweep_D_g        = np.zeros(len(sweep_index))
    sweep_Torque     = np.zeros(len(sweep_index))
    sweep_Power      = np.zeros(len(sweep_index))
    sweep_Current    = np.zeros(len(sweep_index))
    sweep_Copperloss = np.zeros(len(sweep_index))

    variables = input_data["variables"]
    for i in sweep_index:
        if not v_name in variables: continue

        new_value = sweep_value[i]
        variables[v_name]["value"] = new_value
        result = slotted_motor_analysis(variables)
        if result is not False:
            sweep_value[i]      = new_value
            sweep_D_g[i]        = result["dimension"]["D_g"]
            sweep_Current[i]    = result["power"]["I_ph"]
            sweep_Torque[i]     = result["power"]["Torque"]
            sweep_Power[i]      = result["power"]["Power"]
            sweep_Copperloss[i] = result["power"]["P_copper"]

        #print(result)
        #with open('./results.json', 'w') as f:
        #    json.dump(result, f, ensure_ascii=False, indent=4)

    sweep_result = {
        "zeta": sweep_value,
        "D_g": sweep_D_g,
        "Current": sweep_Current,
        "Torque": sweep_Torque,
        "Power": sweep_Power,
        "Copperloss": sweep_Copperloss,
    }
    df = pd.DataFrame(sweep_result)
    print(df)
    df.to_csv('out.csv')
    print('Maximum Torque for the Slotted motor: {}'.format(np.max(sweep_Torque)))

    # 비교 후보군 최종 선정; 스윕 인덱스 구하기
    torque_table = df.iloc[:, 3]
    #print(torque_table)
    arg_selected = torque_table.idxmax()
    #print(arg_selected)

    # 해당 인덱스에 해당하는 해석을 다시 진행(데이터 저장되어 있지 않아서... 노가다 다시)
    new_value = sweep_value[arg_selected]
    variables[v_name]["value"] = new_value
    result = slotted_motor_analysis(variables)
    print(result)
    vCore, vCopper, vMagnet = cal_material_volume_slotted(result)
    print("Material volume; Core, Copper, Magnets, Torque ; for Slotted motor")
    print(vCore, vCopper, vMagnet, result["power"]["Torque"])

    # Slotless 모터 해석을 위한 인풋 데이터 만들기
    # PC와 권선부 밴드폭을 스윕하며 발생토크 플롯팅 해 보기
    # 참고) 추후 sloted motor의 PC값과 같은 PC값에서 발생 토크 비교가 이루어 져야 함
    n_size = 20
    x_range = np.arange(0, n_size)/n_size * 4 + 0.2
    xx = np.zeros((n_size, n_size))
    yy = np.zeros((n_size, n_size))
    zz = np.zeros((n_size, n_size))
    for i, PC in enumerate(x_range):
        g   = variables["g"]["value"]
        D_so = result["dimension"]["D_so"]
        W_sy = result["dimension"]["W_sy"]
        R_s = D_so/2 - W_sy
        T_w_max = (R_s - W_sy - g * (1 + PC)) / (1 + PC)
        y_range = np.arange(0, n_size) / n_size * T_w_max
        for j, T_w in enumerate(y_range):
            xx[i,j] = x_range[i]
            yy[i,j] = y_range[j]

            if j == 0: continue
            T_m = PC * (g + T_w)
            info = generate_slotless_info_from_slotted_motor(result, T_w, T_m)
            XX = cal_coefficient_for_slotless_motor(info, 1)
            T = slotless_motor_analysis(info)
            zz[i, j] = T
            if PC < 1 and T_w < 3:
                vCore, vCopper, vMagnet = cal_material_volume_slotless(info)
                print(vCore, vCopper, vMagnet, T_w, T)
    # x축은 PC, y축은 밴드폭, z축은 발생 토크
    print('Maximum Torque for the Blockcoil motor: {}'.format(np.max(zz)))
    plot_surface(xx, yy, zz, xlabel='PC', ylabel='T_w [mm]', zlabel='Torque [Nm]')


    # 대응 Slotless 모터 특성 해석
    # -------------------------------