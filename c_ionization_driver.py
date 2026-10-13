import os
import numpy as np

import c_electrons_interface as c_core
import ion_config as cfg
import ion_library as ion
import ion_data_process_library as ion_proc

import electron_library as el_lib

import pickle


def run_argon_simulation():
    time_array = np.arange(-cfg.t_0, cfg.t_0, cfg.delta_t, dtype=float)

    placed_cells = ion.placing_cells_for_c_ionization()

    output = c_core.ionization_simulation(
        placed_cells,

        cfg.t_0,
        cfg.delta_t,

        cfg.z_max,
        cfg.start_charge_number_of_particles,

        cfg.w_0,
        cfg.tau,
        cfg.atomic_field,
        cfg.eps,
        np.pi * cfg.w_0 * cfg.w_0,

        cfg.ionization_order_array,
        cfg.ionization_potentials,
        cfg.c_n_l_array,
        cfg.b_l_m_array,
        cfg.n_star_array
    )

    electron_motion_input, number_of_electrons, number_of_fully_ionized_states, \
        fully_ionized_indices, ion_times = output

    all_sorts, all_initial_times, all_p_x, all_p_y, all_p_z = el_lib.electron_parallel_simulation(electron_motion_input)
    all_energies = np.sqrt(1 + all_p_x ** 2 + all_p_y ** 2 + all_p_z ** 2)

    return {
        "time_array": time_array,
        "placed_cells": placed_cells,
        "electron_motion_input": electron_motion_input,
        "number_of_electrons": number_of_electrons,
        "number_of_fully_ionized_states": number_of_fully_ionized_states,
        "fully_ionized_indices": fully_ionized_indices,
        "all_sorts": all_sorts,
        "all_initial_times": all_initial_times,
        "all_p_x": all_p_x,
        "all_p_y": all_p_y,
        "all_p_z": all_p_z,
        "all_energies": all_energies,
        "ion_times": ion_times
    }


def save_pickle(data_output_path):
    # Словарь с разными параметрами, чтобы лишний раз не подключать ion_config
    all_params_dictionary = {
        'n_atoms': cfg.n_atoms,
        'intensity': cfg.intensity,
        'a_0': cfg.a_0,
        'E_0': cfg.atomic_field,
        'w_0': cfg.w_0,
        'tau': cfg.tau,
        'T': cfg.T,
        't_0': cfg.t_0,
        't_electron': cfg.t_electron,
        'delta_t': cfg.delta_t,
        'z_max': cfg.z_max,
        'start_charge_number_of_particles': cfg.start_charge_number_of_particles,
        'form': cfg.form,
        'longitudinal_component': cfg.longitudinal_component,
        'eps': cfg.eps,
        'right_or_left': cfg.right_or_left,
        'wavelength': cfg.wavelength
    }
    dictionary_path = os.path.join(data_output_path, 'all_params_dict.pkl')
    with open(dictionary_path, 'wb') as f:
        pickle.dump(all_params_dictionary, f)


def save_simulation_arrays(simulation_results, data_output_path):

    ion_proc.save_file(data_output_path, 'time_array.npy', simulation_results["time_array"])
    ion_proc.save_file(data_output_path, 'placed_cells.npy', simulation_results["placed_cells"])
    ion_proc.save_file(data_output_path, 'fully_ionized_indices.npy', simulation_results["fully_ionized_indices"])

    ion_proc.save_file(data_output_path, 'electron_motion_input.npy', simulation_results["electron_motion_input"])
    ion_proc.save_file(data_output_path, 'all_electron_sorts.npy', simulation_results["all_sorts"])
    ion_proc.save_file(data_output_path, 'all_initial_times.npy', simulation_results["all_initial_times"])
    ion_proc.save_file(data_output_path, 'all_electron_p_x.npy', simulation_results["all_p_x"])
    ion_proc.save_file(data_output_path, 'all_electron_p_y.npy', simulation_results["all_p_y"])
    ion_proc.save_file(data_output_path, 'all_electron_p_z.npy', simulation_results["all_p_z"])
    ion_proc.save_file(data_output_path, 'all_electron_energies.npy', simulation_results["all_energies"])

    ion_proc.save_file(data_output_path, 'ion_times.npy', simulation_results["ion_times"])


def save_ionization_summary(simulation_results, data_output_path):
    results_of_ionization = {
        "Число электронов": simulation_results["number_of_electrons"],
        "Число полностью ионизированных состояний": simulation_results["number_of_fully_ionized_states"],
        "Число атомов": cfg.n_atoms,
        "Сорт частиц мишени, Z - 1 (0 соотв. нейтральным атомам)": cfg.start_charge_number_of_particles
    }

    with open(os.path.join(data_output_path, 'results_of_simulations.txt'), 'a', encoding='utf-8') as f:
        for key, value in results_of_ionization.items():
            f.write(f"{key}: {value}\n")


def save_simulation_parameters(data_output_path):
    text_params = {
        "Число атомов": cfg.n_atoms,
        "Интенсивность поля в фокусе (Вт/см^2)": f"{cfg.intensity:.2e}",
        "Амплитуда поля (ат. ед.)": f"{cfg.atomic_field:.0f}",
        "Параметр a_0": f"{cfg.a_0:.0f}",
        "Энергия пучка (Дж)": f"{el_lib.pulse_energy_estimation():.0f}",
        "Продольная компонента магнитного поля": cfg.longitudinal_component,
        "Эллиптичность поля": cfg.eps,
        "Радиус перетяжки в длинах волн": cfg.w_0,
        "Длина волны, мкм": cfg.wavelength,
        "Частота поля, 1/с": f"{cfg.frequency:.2e}",
        "Длительность импульса FWHM (omega * tau)": cfg.tau,
        "Длительность импульса FWHM (fs)": f"{cfg.tau / cfg.frequency * 1e15:.1f}",
        "Параметр T огибающей (omega * T)": cfg.T,
        "Параметр T огибающей (fs)": f"{cfg.T / cfg.frequency * 1e15:.1f}",
        "Полная длительность импульса (fs)": f"{np.pi * cfg.T / cfg.frequency * 1e15:.1f}",
        "Длительность симуляции (omega * t)": cfg.t_0,
        "Длительность симуляции (fs)": f"{cfg.t_0 / cfg.frequency * 1e15:.1f}",
        "Длительность симуляции электронов (omega * t)": cfg.t_electron,
        "Разрешение по времени (omega * delta_t)": cfg.delta_t,
        "Максимальное зарядовое число": cfg.z_max,
        "Сорт частиц мишени, Z - 1 (0 соотв. нейтральным атомам)": cfg.start_charge_number_of_particles,
        "Форма мишени в длинах волн": cfg.form,
    }

    with open(os.path.join(data_output_path, 'parameters_of_simulation.txt'), 'a', encoding='utf-8') as f:
        f.write("Параметры симуляции\n")
        for key, value in text_params.items():
            f.write(f"{key}: {value}\n")


def save_simulation_results(simulation_results, data_output_path):
    save_pickle(data_output_path)
    save_simulation_arrays(simulation_results, data_output_path)
    save_ionization_summary(simulation_results, data_output_path)
    save_simulation_parameters(data_output_path)


if __name__ == '__main__':  # НЕ УБИРАТЬ!!! ВАЖНО!!!
    results = run_argon_simulation()
    print('\n')

    output_path = ion_proc.create_timestamp_folder(base_path=r"D:\MC_Ion\Apollon")
    print('output path:', output_path)

    save_simulation_results(results, output_path)
