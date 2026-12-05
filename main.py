import os
import warnings
# 1. 屏蔽显存警告
warnings.filterwarnings("ignore", message="Unable to get available GPU memory")
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from model.net_SMixErrLearningCT_FixedAngel import Gradient_Descent
# from model.net_PromptCT import Gradient_Descent

from data_loader.dataset_blind import Phantom2dDatasettrain, Phantom2dDatasetval, Phantom2dDatasettest, Phantom2dDatasettrain0, Phantom2dDatasetval0, CTLoDoDatasettrain, CTLoDoDatasetval, CTLoDoDatasettest
from trainer.train import Trainer
from trainer.test import Tester, TesterFixedAngel120, TesterFixedAngelShow, TesterFixedAngelFBP, TesterCTLoDo
from head_HM import *
from config import get_config


if __name__ == '__main__':
    args = get_config()
    log(args)
    # model = Gradient_Descent(args)
    # model = PAIL(args)
    # model = FBPCONVNet()
    # model = IRON(args)
    # model = regformer(args)

    if args.phase == 'tr':
        ######## multi-viewer
        # tr_dataset = Phantom2dDatasettrain(args, phase='tr', datadir=args.tr_dir, length=int(args.imagenum_train), angle=[60, 90, 120, 180])
        # vl_dataset = Phantom2dDatasetval(args, phase='vl', datadir=args.vl_dir, length=int(args.imagenum_val), angle=[60, 90, 120, 180])

        tr_dataset = Phantom2dDatasettrain0(args, phase='tr', datadir=args.tr_dir, length=int(args.imagenum_train), angle=120)
        vl_dataset = Phantom2dDatasetval0(args, phase='vl', datadir=args.vl_dir, length=int(args.imagenum_val), angle=120)  #[60, 90, 120, 180]

        train = Trainer(args, model, tr_dset=tr_dataset, vl_dset=vl_dataset)
        train.tr()

    elif args.phase == 'test':
        test_dir = args.test_img_dir  #test data dir
        test_dset = Phantom2dDatasettest(args, phase='test', datadir=test_dir, length=int(args.imagenum_test))
        # test = Tester(args, model, test_dset=test_dset)
        test = TesterFixedAngel120(args, model, test_dset=test_dset)
        test.test()
    print('[*] Finish!')







