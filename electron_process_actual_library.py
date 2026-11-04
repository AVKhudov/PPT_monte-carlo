import matplotlib.pyplot as plt
import numpy as np
import os

from matplotlib.patches import Patch


def electron_phi_energy_chart_sorted_latex(
        p_x,
        p_y,
        p_z,

        energies,
        sorts,

        params_dict,
        mask=True,

        left_energy_value=1.,
        right_energy_value=np.inf,

        custom_sorts=None,

        save=False,
        pic_title=None,
        path=None,

        i_p_legend=True,

        x_axis_visible=True,
        y_axis_visible=True,

        letter_fontsize=26,
        captions_fontsize=22,
        ticks_fontsize=26,
        labels_fontsize=26,

        w_0_caption=False,
        w_0_caption_vertical_position=0.95,
        w_0_caption_horizontal_position=0.98,

        letter_caption='(a)',
        letter_caption_vertical_position=0.95,
        letter_caption_horizontal_position=0.98,

        crossed_field_curve=False,
        theta_min_estimated_caption_vertical_position=0.95,
        theta_min_estimated_caption_horizontal_position=0.98,

        intensity_caption=False,
        intensity_caption_vertical_position=0.95,
        intensity_caption_horizontal_position=0.98,

        form_caption=False,
        form_caption_vertical_position=0.95,
        form_caption_horizontal_position=0.98,

        eps_caption=False,
        eps_caption_vertical_position=0.95,
        eps_caption_horizontal_position=0.98,

        long_h_caption=False,
        long_h_caption_vertical_position=0.95,
        long_h_caption_horizontal_position=0.98,

        high_energy_angle_caption=False,
        high_energy_angle_caption_vertical_position=0.95,
        high_energy_angle_caption_horizontal_position=0.98
):
    # Маска электронов, летящих назад
    if mask:
        wrong_idx = np.where(p_x < 0.)[0]
        print('el_proc.electron_phi_angle_energy_chart_sorted warning:')
        print(f'- p_x < 0. electrons indices: {wrong_idx}')
        print(f'- number of electrons with p_x < 0.: '
              f'{len(wrong_idx)} of {len(p_x)}')

        if np.size(wrong_idx) != 0:
            p_x = np.delete(p_x, wrong_idx)
            p_y = np.delete(p_y, wrong_idx)
            p_z = np.delete(p_z, wrong_idx)
            energies = np.delete(energies, wrong_idx)
            sorts = np.delete(sorts, wrong_idx)

    # Отбор по энергии
    idx_condition = (
        (left_energy_value <= energies)
        & (energies < right_energy_value)
    )
    energies_idx = np.where(idx_condition)[0]

    p_transverse_array = np.sqrt(
        p_y[energies_idx] ** 2 + p_z[energies_idx] ** 2
    )

    radian_angles = np.arctan2(
        p_transverse_array, p_x[energies_idx]
    )
    angles_for_plot = radian_angles * 180. / np.pi

    energies_for_plot = energies[energies_idx]
    sorts_for_plot = sorts[energies_idx]

    if custom_sorts is None:
        sorts_collection = np.unique(sorts_for_plot)
    else:
        sorts_collection = np.array(custom_sorts)

    colors = [
        '#ADFF2F', '#68E042', '#32CD32', '#008000',
        '#556B2F', '#6A6B2F', '#9C953A', '#C4BB40',
        '#FFFF00', '#FFDD00', '#FFC300', '#FFAF00',
        '#FF8C00', '#FF4500', '#FF0000', '#D53015',
        '#8B0000', 'black'
    ]

    sort_colors = {
        sort: colors[sort - 1]
        for sort in range(1, len(colors) + 1)
    }

    available_sorts = []

    fig, ax = plt.subplots(figsize=(12, 12))

    ax.set_position([0.1, 0.1, 0.7, 0.7])

    for single_sort in sorts_collection:
        single_sort_idx = np.where(
            sorts_for_plot == single_sort
        )[0]

        if np.size(single_sort_idx) == 0:
            print(f'There is no any data for sort {single_sort}')
            continue

        available_sorts.append(single_sort)

        current_energies = energies_for_plot[single_sort_idx]
        current_angles = angles_for_plot[single_sort_idx]

        ax.scatter(
            current_angles,
            current_energies,
            s=8,
            c=sort_colors[single_sort]
        )

    ax.set_yscale('log')

    ax.set_xlim(-2.09, 94.49)
    ax.set_ylim(0.65, 3000.0)

    x_lim = ax.get_xlim()
    y_lim = ax.get_ylim()

    print(f'Scatter plot x limit: {x_lim}')
    print(f'Scatter plot y limit: {y_lim}')

    # Видимость меток и подписей к осям Ox и Oy
    ax.xaxis.set_visible(x_axis_visible)
    ax.yaxis.set_visible(y_axis_visible)

    ax.tick_params(axis='both', labelsize=ticks_fontsize)

    # Подписи к осям Ox и Oy
    ax.set_xlabel(
        r'$\theta, \, \mathrm{deg}$',
        fontsize=labels_fontsize
    )

    ax.set_ylabel(
        r'$\gamma$',
        fontsize=labels_fontsize,
        rotation=0
    )
    ax.yaxis.set_label_coords(-0.08, 0.425)

    if i_p_legend:
        # Легенда
        legend_elements = [
            Patch(
                facecolor=sort_colors[single_sort],
                label=rf'${int(single_sort)}$'
            )
            for single_sort in available_sorts
        ]

        ax.legend(
            handles=legend_elements,
            loc='center left',
            bbox_to_anchor=(1.02, 0.5),
            fontsize=36,
            title_fontsize=36,
            labelspacing=0.5,
            handlelength=2.0,
            borderpad=1.0
        )

    if letter_caption is not None:
        ax.text(
            letter_caption_horizontal_position,
            letter_caption_vertical_position,
            rf'{letter_caption}',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=letter_fontsize
        )

    # Кривая для скрещенных полей
    if crossed_field_curve:
        def curve(x):
            return 2. / np.tan(x) ** 2

        stride = 1
        max_curve_radian_angle = np.pi / 4.

        curve_angles = np.sort(radian_angles[::stride])[200:]

        curve_angles_mask = (
            curve_angles < max_curve_radian_angle
        )
        curve_angles_truncated = curve_angles[curve_angles_mask]

        curve_values = [
            curve(angle) for angle in curve_angles_truncated
        ]

        ax.plot(
            curve_angles_truncated * 180. / np.pi,
            curve_values,
            linewidth=4
        )

        theta_min_estimated = (
            2. / params_dict['a_0'] * 180. / np.pi
        )

        ax.text(
            theta_min_estimated_caption_horizontal_position,
            theta_min_estimated_caption_vertical_position,
            rf'$\theta_{{\min}}^{{\mathrm{{theory}}}}'
            rf' = {theta_min_estimated:.2f}^\circ$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=captions_fontsize
        )

    if w_0_caption:
        w_0 = params_dict['w_0']
        ax.text(
            w_0_caption_horizontal_position,
            w_0_caption_vertical_position,
            rf'$w_{{0}} = {w_0}\lambda$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=captions_fontsize
        )

    # Интенсивность
    if intensity_caption:
        ax.text(
            intensity_caption_horizontal_position,
            intensity_caption_vertical_position,
            rf'$I = 1 \times 10^{{23}} \, \mathrm{{W/cm^2}}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=captions_fontsize
        )

    # Форма мишени
    if form_caption:
        ax.text(
            form_caption_horizontal_position,
            form_caption_vertical_position,
            rf'$\mathrm{{form}} = {params_dict["form"]}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=captions_fontsize
        )

    # Эллиптичность
    if eps_caption:
        ax.text(
            eps_caption_horizontal_position,
            eps_caption_vertical_position,
            rf'$\rho = {params_dict["eps"]}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=captions_fontsize
        )

    # Продольная компонента магнитного поля
    if long_h_caption:
        long_status = params_dict["longitudinal_component"]
        ax.text(
            long_h_caption_horizontal_position,
            long_h_caption_vertical_position,
            rf'$\mathrm{{long}} \, \mathrm{{H}}:\ \mathrm{{{long_status}}}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=captions_fontsize
        )

    # Средний угол наиболее энергичных электронов
    if high_energy_angle_caption:
        energies_sorted = np.sort(energies_for_plot)[::-1]
        high_energy = energies_sorted[10]

        high_energies_idx = np.where(
            energies_for_plot > high_energy
        )[0]
        high_energies_angles = angles_for_plot[high_energies_idx]
        high_en_angle_value = np.mean(high_energies_angles)

        ax.text(
            high_energy_angle_caption_horizontal_position,
            high_energy_angle_caption_vertical_position,
            rf'$\theta_{{\min}}^{{\mathrm{{sim}}}} = '
            rf'{high_en_angle_value:.2f}^\circ$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=captions_fontsize
        )

    #plt.tight_layout()

    # Сохранение или отображение
    if save:
        if pic_title is None:
            default_title = (
                f'phi_angle_energy_distribution_'
                f'{left_energy_value}_{right_energy_value}_energies.jpg'
            )
            title = default_title
        else:
            title = pic_title

        if path is None:
            default_path = r"C:\Users\Dns\Desktop"
            file_path = os.path.join(default_path, title)
        else:
            file_path = os.path.join(path, title)

        plt.savefig(file_path, bbox_inches='tight', dpi=200)
        plt.close()
    else:
        plt.show()


def electron_psi_theta_distribution_latex(
        p_x,
        p_y,
        p_z,

        energies,
        sorts,

        params_dict,
        mask=True,

        left_energy_value=1.,
        right_energy_value=np.inf,

        custom_sorts=None,

        save=False,
        pic_title=None,
        path=None,

        i_p_legend=True,

        intensity_caption=False,
        intensity_caption_vertical_position=0.95,
        intensity_caption_horizontal_position=0.98,

        pulse_energy_caption=False,
        pulse_energy_caption_vertical_position=0.95,
        pulse_energy_caption_horizontal_position=0.98,

        form_caption=False,
        form_caption_vertical_position=0.95,
        form_caption_horizontal_position=0.98,

        eps_caption=False,
        eps_caption_vertical_position=0.95,
        eps_caption_horizontal_position=0.98,

        long_h_caption=False,
        long_h_caption_vertical_position=0.95,
        long_h_caption_horizontal_position=0.98,
):
    # Маска электронов, летящих назад
    if mask:
        wrong_idx = np.where(p_x < 0.)[0]
        print('el_proc.electron_psi_theta_distribution warning:')
        print(f'- p_x < 0. electrons indices: {wrong_idx}')
        print(f'- number of electrons with p_x < 0.: '
              f'{len(wrong_idx)} of {len(p_x)}')

        if np.size(wrong_idx) != 0:
            p_x = np.delete(p_x, wrong_idx)
            p_y = np.delete(p_y, wrong_idx)
            p_z = np.delete(p_z, wrong_idx)
            energies = np.delete(energies, wrong_idx)
            sorts = np.delete(sorts, wrong_idx)

    # Отбор по энергии
    idx_condition = (
        (left_energy_value <= energies)
        & (energies < right_energy_value)
    )
    energies_idx = np.where(idx_condition)[0]

    p_transverse_array = np.sqrt(
        p_y[energies_idx] ** 2 + p_z[energies_idx] ** 2
    )

    theta_radian_angles = np.arctan2(
        p_transverse_array, p_x[energies_idx]
    )
    theta_angles_for_plot = theta_radian_angles * 180. / np.pi

    psi_radian_angles = np.arctan2(
        p_y[energies_idx], p_x[energies_idx]
    )
    psi_angles_for_plot = psi_radian_angles * 180. / np.pi

    sorts_for_plot = sorts[energies_idx]

    if custom_sorts is None:
        sorts_collection = np.unique(sorts_for_plot)
    else:
        sorts_collection = np.array(custom_sorts)

    colors = [
        '#ADFF2F', '#68E042', '#32CD32', '#008000',
        '#556B2F', '#6A6B2F', '#9C953A', '#C4BB40',
        '#FFFF00', '#FFDD00', '#FFC300', '#FFAF00',
        '#FF8C00', '#FF4500', '#FF0000', '#D53015',
        '#8B0000', 'black'
    ]

    sort_colors = {
        sort: colors[sort - 1]
        for sort in range(1, len(colors) + 1)
    }

    available_sorts = []

    fig, ax = plt.subplots(figsize=(12, 12))

    ax.set_position([0.1, 0.1, 0.7, 0.7])

    for single_sort in sorts_collection:
        single_sort_idx = np.where(
            sorts_for_plot == single_sort
        )[0]

        if np.size(single_sort_idx) == 0:
            print(f'There is no any data for sort {single_sort}')
            continue

        available_sorts.append(single_sort)

        current_theta_angles = theta_angles_for_plot[single_sort_idx]
        current_psi_angles = psi_angles_for_plot[single_sort_idx]

        plt.scatter(
            current_theta_angles,
            current_psi_angles,
            s=8,
            c=sort_colors[single_sort]
        )

    #ax = plt.gca()
    #ax.set_yscale('log')

    ax.tick_params(axis='both', labelsize=22)

    # Оси
    ax.set_xlabel(
        r'$\theta, \, \mathrm{deg}$',
        fontsize=22
    )
    ax.set_ylabel(
        r'$\psi, \, \mathrm{deg}$',
        fontsize=22
    )

    if i_p_legend:
        # Легенда
        legend_elements = [
            Patch(
                facecolor=sort_colors[single_sort],
                label=rf'${int(single_sort)}$'
            )
            for single_sort in available_sorts
        ]

        ax.legend(
            handles=legend_elements,
            loc='center left',
            bbox_to_anchor=(1.02, 0.5),
            fontsize=20,
            title='$I_p \; \mathrm{number}$',
            title_fontsize=18,
            labelspacing=2.0,
            handlelength=2.0,
            borderpad=1.0
        )

    # Интенсивность
    if intensity_caption:
        ax.text(
            intensity_caption_horizontal_position,
            intensity_caption_vertical_position,
            rf'$I = 1 \times 10^{{23}} \, \mathrm{{W/cm^2}}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    if pulse_energy_caption:
        ax.text(
            pulse_energy_caption_horizontal_position,
            pulse_energy_caption_vertical_position,
            rf'$E = 70 \, \mathrm{{J}}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Форма импульса
    if form_caption:
        ax.text(
            form_caption_horizontal_position,
            form_caption_vertical_position,
            rf'$\mathrm{{form}} = {params_dict["form"]}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Эллиптичность
    if eps_caption:
        ax.text(
            eps_caption_horizontal_position,
            eps_caption_vertical_position,
            rf'$\rho = {params_dict["eps"]}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Продольная компонента магнитного поля
    if long_h_caption:
        long_status = params_dict["longitudinal_component"]
        ax.text(
            long_h_caption_horizontal_position,
            long_h_caption_vertical_position,
            rf'$\mathrm{{long}} \, \mathrm{{H}}:\ \mathrm{{{long_status}}}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Сохранение или отображение
    if save:
        if pic_title is None:
            default_title = (
                f'phi_angle_energy_distribution_'
                f'{left_energy_value}_{right_energy_value}_energies.jpg'
            )
            title = default_title
        else:
            title = pic_title

        if path is None:
            default_path = r"C:\Users\Dns\Desktop"
            file_path = os.path.join(default_path, title)
        else:
            file_path = os.path.join(path, title)

        plt.savefig(file_path, bbox_inches='tight', dpi=200)
        plt.close()
    else:
        plt.show()


def psi_theta_polar_plot(
        p_x,
        p_y,
        p_z,

        energies,

        params_dict,
        mask=True,

        left_energy_value=1.,
        right_energy_value=np.inf,

        angle_max_value=90.,
        angle_min_value=-90.,

        save=False,
        pic_title=None,
        path=None,

        intensity_caption=False,
        intensity_caption_vertical_position=0.95,
        intensity_caption_horizontal_position=0.98,

        pulse_energy_caption=False,
        pulse_energy_caption_vertical_position=0.95,
        pulse_energy_caption_horizontal_position=0.98,

        form_caption=False,
        form_caption_vertical_position=0.95,
        form_caption_horizontal_position=0.98,

        eps_caption=False,
        eps_caption_vertical_position=0.95,
        eps_caption_horizontal_position=0.98,

        long_h_caption=False,
        long_h_caption_vertical_position=0.95,
        long_h_caption_horizontal_position=0.98,
):
    if mask:
        wrong_idx = np.where(p_x < 0.)[0]
        print('el_proc.psi_theta_polar_plot warning:')
        print(f'- p_x < 0. electrons indices: {wrong_idx}')
        print(f'- number of electrons with p_x < 0.: '
              f'{len(wrong_idx)} of {len(p_x)}')

        if np.size(wrong_idx) != 0:
            p_x = np.delete(p_x, wrong_idx)
            p_y = np.delete(p_y, wrong_idx)
            p_z = np.delete(p_z, wrong_idx)
            energies = np.delete(energies, wrong_idx)

    # Отбор по энергии
    idx_condition = (
        (left_energy_value <= energies)
        & (energies < right_energy_value)
    )
    energies_idx = np.where(idx_condition)[0]

    p_transverse_array = np.sqrt(
        p_y[energies_idx] ** 2 + p_z[energies_idx] ** 2
    )

    theta_radian_angles = np.arctan2(
        p_transverse_array, p_x[energies_idx]
    )
    theta_angles_for_plot = theta_radian_angles * 180. / np.pi

    psi_radian_angles = np.arctan2(
        p_y[energies_idx], p_x[energies_idx]
    )

    fig, ax = plt.subplots(
        figsize=(12, 12),
        subplot_kw={'projection': 'polar'}
    )

    # Scatter plot
    ax.scatter(
        psi_radian_angles,
        theta_angles_for_plot,
        s=8,
        c='#008000'
    )

    ax.set_thetamax(angle_max_value)
    ax.set_thetamin(angle_min_value)

    # Интенсивность
    if intensity_caption:
        ax.text(
            intensity_caption_horizontal_position,
            intensity_caption_vertical_position,
            rf'$I = 1 \times 10^{{23}} \\, \mathrm{{W/cm^2}}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Энергия импульса
    if pulse_energy_caption:
        ax.text(
            pulse_energy_caption_horizontal_position,
            pulse_energy_caption_vertical_position,
            rf'$E = 70 \\, \mathrm{{J}}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Форма импульса
    if form_caption:
        ax.text(
            form_caption_horizontal_position,
            form_caption_vertical_position,
            rf'$\mathrm{{form}} = {params_dict["form"]}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Эллиптичность
    if eps_caption:
        ax.text(
            eps_caption_horizontal_position,
            eps_caption_vertical_position,
            rf'$\rho = {params_dict["eps"]}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Продольная компонента магнитного поля
    if long_h_caption:
        long_status = params_dict["longitudinal_component"]
        ax.text(
            long_h_caption_horizontal_position,
            long_h_caption_vertical_position,
            rf'$\mathrm{{long}} \\, \mathrm{{H}}:\ \mathrm{{{long_status}}}$',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=22
        )

    # Сохранение или отображение
    if save:
        if pic_title is None:
            default_title = (
                f'psi_theta_polar_plot_'
                f'{left_energy_value}_{right_energy_value}_energies.jpg'
            )
            title = default_title
        else:
            title = pic_title

        if path is None:
            default_path = r"C:\Users\Dns\Desktop"
            file_path = os.path.join(default_path, title)
        else:
            file_path = os.path.join(path, title)

        plt.savefig(file_path, bbox_inches='tight', dpi=200)
        plt.close()
    else:
        plt.show()
