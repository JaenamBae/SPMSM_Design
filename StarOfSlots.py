# -*- coding: utf-8 -*-

import numpy as np

# 3상에 한함
class StarOfSlots:
    def __init__(self, N_poles, N_slots):
        self._N_poles = N_poles
        self._N_slots = N_slots

    def calculate(self, yq=None):
        if ((self._N_poles % 2) == 1) or (self._N_poles <= 0):
            return False, None, None, None, None
        if ((self._N_slots % 3) != 0) or (self._N_slots <= 0):
            return False, None, None, None, None

        # Machine periodicity
        t = self.periodicity()
        if self._N_slots % (3*t) != 0:
            return False, None, None, None, None

        # yq는 코일 쓰로우
        # 주어지지 않은 경우 코일피치가 극피치에 가깝게 코일 쓰로우 결정
        if (yq is None) or (yq == 0):
            yq = int(self._N_slots / self._N_poles)
            if yq < 1: yq = 1

        # everything OK
        # 와인딩 패턴 만들기
        pitch_angle = 360 / self._N_slots * self._N_poles / 2
        sector_angle = 60

        section_map = {1: "CoilA", 3: "CoilB", 2: "ReCoilC", -1: "ReCoilA", -3: "ReCoilB", -2: "CoilC"}
        t_slots = int(self._N_slots / t)
        #layout = np.zeros((t_slots, 2), dtype=np.int64)
        n_phaseA = 0
        n_phaseB = 0
        n_phaseC = 0
        layout = [[0 for col in range(2)] for row in range(t_slots)]
        for i in range(t_slots):
            slot_angle = (pitch_angle * i) % 360
            sector = int(slot_angle / sector_angle)
            phaseNo_on_top = (sector % 3)
            direction = (sector == phaseNo_on_top)
            if direction:
                sgn = 1
            else:
                sgn = -1

            if phaseNo_on_top == 0:
                coil_number = n_phaseA
            elif phaseNo_on_top == 1:
                coil_number = n_phaseB
            else:
                coil_number = n_phaseC

            coilName = section_map[(phaseNo_on_top + 1)*sgn]
            layout[i][0] = "{}_{}".format(coilName, coil_number)

            coilName = section_map[-(phaseNo_on_top + 1)*sgn]
            layout[(i + yq) % t_slots][1] = "{}_{}".format(coilName, coil_number)

            if phaseNo_on_top == 0: n_phaseA = n_phaseA + 1
            if phaseNo_on_top == 1: n_phaseB = n_phaseB + 1
            if phaseNo_on_top == 2: n_phaseC = n_phaseC + 1

        v = int(self._N_poles/2)
        k_wd = self.distribute_factor(layout, v)
        k_wp = self.pitch_factor(yq, v)

        return True, layout, yq, k_wd, k_wp

    def pitch_factor(self, yq, v=1):
        pitch_angle = 2*np.pi / self._N_slots * yq * v
        k_p = np.sin(pitch_angle/2)
        return np.fabs(k_p)

    def distribute_factor(self, layout, v):
        scalar_length = 0
        vector_sum_x = 0
        vector_sum_y = 0
        for slotNo, coil in enumerate(layout):
            # 한상에 대해서만 계산 하면 됨
            if "A" in coil[0]:
                pitch_angle = 2 * np.pi / self._N_slots * v * slotNo

                # 음의 값이면 극성이 반대 --> 180도 위상 반전시킴
                if "Re" in coil[0]:
                    pitch_angle = pitch_angle - np.pi

                vector_sum_x = vector_sum_x + np.cos(pitch_angle)
                vector_sum_y = vector_sum_y + np.sin(pitch_angle)
                scalar_length = scalar_length + 1
        vector_length = np.sqrt(vector_sum_x**2 + vector_sum_y**2)
        k_wd = vector_length/scalar_length

        return k_wd

    # 극쌍을 유지한 채 가질수 있는 최대 주기수/ 반주기 고려 안함
    def periodicity(self):
        return np.gcd(int(self._N_poles/2), self._N_slots)

    def get_MMF_vector_of_phaseA(self, layout, yq):
        vector_sum_x = 0
        vector_sum_y = 0
        for slotNo, coil in enumerate(layout):
            # 한상에 대해서만 계산 하면 됨
            if "A" in coil[0]:
                pitch_angle = 2 * np.pi / self._N_slots * self._N_poles/2 * slotNo

                # 음의 값이면 극성이 반대 --> 180도 위상 반전시킴
                if "Re" in coil[0]:
                    pitch_angle = pitch_angle - np.pi

                vector_sum_x = vector_sum_x + np.cos(pitch_angle)
                vector_sum_y = vector_sum_y + np.sin(pitch_angle)

        # get_MMF_vector_of_phaseA 에서 사용할 것임
        angle_a = np.arctan2(vector_sum_y, vector_sum_x) * 180 / np.pi * 2 / self._N_poles
        angle_a = angle_a + 180 / self._N_slots * yq
        return angle_a