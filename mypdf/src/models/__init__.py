#!/usr/bin/env python3
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from .latefusion_pdf import MultimodalLateFusionClf_pdf
MODELS = {

    'latefusion_pdf':MultimodalLateFusionClf_pdf
}


def get_model(args):
    # print(args.model)
    return MODELS[args.model](args)
