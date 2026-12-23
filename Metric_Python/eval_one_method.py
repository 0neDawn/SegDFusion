import numpy as np
from PIL import Image
if __package__:
    from .Metric import *
else:
    from Metric import *
from natsort import natsorted
from tqdm import tqdm
import os
import warnings
from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")


def write_excel(excel_name='metric.xlsx', worksheet_name='VIF', column_index=0, data=None):
    try:
        workbook = load_workbook(excel_name)
    except FileNotFoundError:
        workbook = Workbook()

    if worksheet_name in workbook.sheetnames:
        worksheet = workbook[worksheet_name]
    else:
        worksheet = workbook.create_sheet(title=worksheet_name)

    column = get_column_letter(column_index + 1)
    for i, value in enumerate(data):
        cell = worksheet[column + str(i + 1)]
        cell.value = value

    workbook.save(excel_name)


def evaluation_one(ir_name, vi_name, f_name):
    f_img = Image.open(f_name).convert('L')
    ir_img = Image.open(ir_name).convert('L')
    vi_img = Image.open(vi_name).convert('L')

    w, h = f_img.size

    # 分别检查 IR / VI 与融合图尺寸，必要时对源图进行双三次插值
    if ir_img.size != f_img.size:
        ir_img = ir_img.resize((w, h), Image.BICUBIC)

    if vi_img.size != f_img.size:
        vi_img = vi_img.resize((w, h), Image.BICUBIC)

    f_img_int = np.array(f_img).astype(np.int32)
    f_img_double = np.array(f_img).astype(np.float32)

    ir_img_int = np.array(ir_img).astype(np.int32)
    ir_img_double = np.array(ir_img).astype(np.float32)

    vi_img_int = np.array(vi_img).astype(np.int32)
    vi_img_double = np.array(vi_img).astype(np.float32)

    EN = EN_function(f_img_int)
    MI = MI_function(ir_img_int, vi_img_int, f_img_int, gray_level=256)

    SF = SF_function(f_img_double)
    SD = SD_function(f_img_double)
    AG = AG_function(f_img_double)
    PSNR = PSNR_function(ir_img_double, vi_img_double, f_img_double)
    MSE = MSE_function(ir_img_double, vi_img_double, f_img_double)
    VIF = VIF_function(ir_img_double, vi_img_double, f_img_double)
    CC = CC_function(ir_img_double, vi_img_double, f_img_double)
    SCD = SCD_function(ir_img_double, vi_img_double, f_img_double)
    Qabf = Qabf_function(ir_img_double, vi_img_double, f_img_double)
    Nabf = Nabf_function(ir_img_double, vi_img_double, f_img_double)
    SSIM = SSIM_function(ir_img_double, vi_img_double, f_img_double)
    MS_SSIM = MS_SSIM_function(ir_img_double, vi_img_double, f_img_double)

    return EN, MI, SF, AG, SD, CC, SCD, VIF, MSE, PSNR, Qabf, Nabf, SSIM, MS_SSIM


if __name__ == '__main__':
    with_mean = True

    EN_list = []
    MI_list = []
    SF_list = []
    AG_list = []
    SD_list = []
    CC_list = []
    SCD_list = []
    VIF_list = []
    MSE_list = []
    PSNR_list = []
    Qabf_list = []
    Nabf_list = []
    SSIM_list = []
    MS_SSIM_list = []

    filename_list = ['']

    dataset_name = ''
    Method = ''

    ir_dir = 'data/M3FD/ir'
    vi_dir = 'data/M3FD/vi'

    # 融合结果目录；融合图像扩展名固定为 .png
    f_dir = os.path.join('OUTPUT/M3FD', dataset_name, Method)

    save_dir = 'Metric/M3FD'
    os.makedirs(save_dir, exist_ok=True)

    metric_save_name = os.path.join(
        save_dir,
        'metric_{}_{}.xlsx'.format(dataset_name, Method)
    )

    # 只读取图像文件，防止目录中的其它文件干扰评估
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    filelist = [
        x for x in natsorted(os.listdir(ir_dir))
        if x.lower().endswith(valid_exts)
    ]

    eval_bar = tqdm(filelist)

    for _, item in enumerate(eval_bar):
        # IR / VI 输入保持原始文件名，例如 01.jpg
        ir_name = os.path.join(ir_dir, item)
        vi_name = os.path.join(vi_dir, item)

        # 融合结果按同名 PNG 查找：01.jpg -> 01.png
        stem = os.path.splitext(item)[0]
        f_name = os.path.join(f_dir, stem + '.png')

        # 文件存在性检查
        if not os.path.exists(ir_name):
            print(f'\n[ERROR] IR image not found: {ir_name}')
            continue

        if not os.path.exists(vi_name):
            print(f'\n[ERROR] VI image not found: {vi_name}')
            continue

        if not os.path.exists(f_name):
            print(f'\n[ERROR] Fused image not found: {f_name}')
            continue

        EN, MI, SF, AG, SD, CC, SCD, VIF, MSE, PSNR, Qabf, Nabf, SSIM, MS_SSIM = evaluation_one(
            ir_name,
            vi_name,
            f_name
        )

        EN_list.append(EN)
        MI_list.append(MI)
        SF_list.append(SF)
        AG_list.append(AG)
        SD_list.append(SD)
        CC_list.append(CC)
        SCD_list.append(SCD)
        VIF_list.append(VIF)
        MSE_list.append(MSE)
        PSNR_list.append(PSNR)
        Qabf_list.append(Qabf)
        Nabf_list.append(Nabf)
        SSIM_list.append(SSIM)
        MS_SSIM_list.append(MS_SSIM)

        filename_list.append(item)
        eval_bar.set_description("{} | {}".format(Method, item))

    if len(EN_list) == 0:
        raise RuntimeError(
            "No valid image pairs were evaluated. "
            "Please check ir_dir, vi_dir, f_dir and filename correspondence."
        )

    if with_mean:
        # 先基于真实样本计算 mean/std，避免把 mean 本身误计入 std
        metric_lists = {
            'EN': EN_list,
            'MI': MI_list,
            'SF': SF_list,
            'AG': AG_list,
            'SD': SD_list,
            'CC': CC_list,
            'SCD': SCD_list,
            'VIF': VIF_list,
            'MSE': MSE_list,
            'PSNR': PSNR_list,
            'Qabf': Qabf_list,
            'Nabf': Nabf_list,
            'SSIM': SSIM_list,
            'MS_SSIM': MS_SSIM_list,
        }

        means = {k: np.mean(v) for k, v in metric_lists.items()}
        stds = {k: np.std(v) for k, v in metric_lists.items()}

        for k, v in metric_lists.items():
            v.append(means[k])
        filename_list.append('mean')

        for k, v in metric_lists.items():
            v.append(stds[k])
        filename_list.append('std')

    # 保留三位小数
    EN_list = [round(float(x), 3) for x in EN_list]
    MI_list = [round(float(x), 3) for x in MI_list]
    SF_list = [round(float(x), 3) for x in SF_list]
    AG_list = [round(float(x), 3) for x in AG_list]
    SD_list = [round(float(x), 3) for x in SD_list]
    CC_list = [round(float(x), 3) for x in CC_list]
    SCD_list = [round(float(x), 3) for x in SCD_list]
    VIF_list = [round(float(x), 3) for x in VIF_list]
    MSE_list = [round(float(x), 3) for x in MSE_list]
    PSNR_list = [round(float(x), 3) for x in PSNR_list]
    Qabf_list = [round(float(x), 3) for x in Qabf_list]
    Nabf_list = [round(float(x), 3) for x in Nabf_list]
    SSIM_list = [round(float(x), 3) for x in SSIM_list]
    MS_SSIM_list = [round(float(x), 3) for x in MS_SSIM_list]

    EN_list.insert(0, '{}'.format(Method))
    MI_list.insert(0, '{}'.format(Method))
    SF_list.insert(0, '{}'.format(Method))
    AG_list.insert(0, '{}'.format(Method))
    SD_list.insert(0, '{}'.format(Method))
    CC_list.insert(0, '{}'.format(Method))
    SCD_list.insert(0, '{}'.format(Method))
    VIF_list.insert(0, '{}'.format(Method))
    MSE_list.insert(0, '{}'.format(Method))
    PSNR_list.insert(0, '{}'.format(Method))
    Qabf_list.insert(0, '{}'.format(Method))
    Nabf_list.insert(0, '{}'.format(Method))
    SSIM_list.insert(0, '{}'.format(Method))
    MS_SSIM_list.insert(0, '{}'.format(Method))

    write_excel(metric_save_name, 'EN', 0, filename_list)
    write_excel(metric_save_name, 'MI', 0, filename_list)
    write_excel(metric_save_name, 'SF', 0, filename_list)
    write_excel(metric_save_name, 'AG', 0, filename_list)
    write_excel(metric_save_name, 'SD', 0, filename_list)
    write_excel(metric_save_name, 'CC', 0, filename_list)
    write_excel(metric_save_name, 'SCD', 0, filename_list)
    write_excel(metric_save_name, 'VIF', 0, filename_list)
    write_excel(metric_save_name, 'MSE', 0, filename_list)
    write_excel(metric_save_name, 'PSNR', 0, filename_list)
    write_excel(metric_save_name, 'Qabf', 0, filename_list)
    write_excel(metric_save_name, 'Nabf', 0, filename_list)
    write_excel(metric_save_name, 'SSIM', 0, filename_list)
    write_excel(metric_save_name, 'MS_SSIM', 0, filename_list)

    write_excel(metric_save_name, 'EN', 1, EN_list)
    write_excel(metric_save_name, 'MI', 1, MI_list)
    write_excel(metric_save_name, 'SF', 1, SF_list)
    write_excel(metric_save_name, 'AG', 1, AG_list)
    write_excel(metric_save_name, 'SD', 1, SD_list)
    write_excel(metric_save_name, 'CC', 1, CC_list)
    write_excel(metric_save_name, 'SCD', 1, SCD_list)
    write_excel(metric_save_name, 'VIF', 1, VIF_list)
    write_excel(metric_save_name, 'MSE', 1, MSE_list)
    write_excel(metric_save_name, 'PSNR', 1, PSNR_list)
    write_excel(metric_save_name, 'Qabf', 1, Qabf_list)
    write_excel(metric_save_name, 'Nabf', 1, Nabf_list)
    write_excel(metric_save_name, 'SSIM', 1, SSIM_list)
    write_excel(metric_save_name, 'MS_SSIM', 1, MS_SSIM_list)

    print('\nEvaluation completed.')
    print(f'Metric file saved to: {metric_save_name}')
