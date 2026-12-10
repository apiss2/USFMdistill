SOURCES = {
    "fetal_planes": dict(
        title="FETAL_PLANES_DB (maternal-fetal planes)",
        license="CC BY 4.0",
        page="https://zenodo.org/records/3904280",
        cite="Burgos-Artizzu et al., Sci Rep 2020, doi:10.1038/s41598-020-67076-5",
        files=[
            (
                "FETAL_PLANES_ZENODO.zip",
                "url:https://zenodo.org/api/records/3904280/files/FETAL_PLANES_ZENODO.zip/content",
            )
        ],
    ),
    "aul": dict(
        title="AUL annotated ultrasound liver",
        license="CC BY 4.0",
        page="https://zenodo.org/records/7272660",
        cite="Xu et al., Annotated Ultrasound Liver images, doi:10.5281/zenodo.7272660",
        files=[
            (n + ".zip", f"url:https://zenodo.org/api/records/7272660/files/{n}.zip/content")
            for n in ("Benign", "Malignant", "Normal")
        ],
    ),
    "psfhs": dict(
        title="PSFHS pubic symphysis-fetal head (intrapartum, FH-PS-AoP family)",
        license="CC BY 4.0 (see zenodo page)",
        page="https://zenodo.org/records/10969427",
        cite="Chen et al., Sci Data 2024, PSFHS, doi:10.5281/zenodo.10969427",
        files=[("PSFHS.zip", "url:https://zenodo.org/api/records/10969427/files/PSFHS.zip/content")],
    ),
    "busbra": dict(
        title="BUS-BRA breast",
        license="CC BY 4.0",
        page="https://zenodo.org/records/8231412",
        cite="Gomez-Flores et al., Med Phys 2024, doi:10.1002/mp.16812",
        files=[("BUSBRA.zip", "url:https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content")],
    ),
    "stmus": dict(
        title="STMUS skeletal muscle (transverse MSK)",
        license="CC BY 4.0",
        page="https://data.mendeley.com/datasets/3jykz7wz8d/1",
        cite="Marzola et al., Comput Biol Med 2021, doi:10.1016/j.compbiomed.2021.104623",
        files=[
            (
                "dataset.zip",
                "url:https://data.mendeley.com/public-files/datasets/3jykz7wz8d/files/b1601a22-98a5-41ce-9fbb-54dd21834b55/file_downloaded",
            )
        ],
    ),
    "uf1990": dict(
        title="UF1990 uterine fibroid",
        license="CC BY 4.0",
        page="https://data.mendeley.com/datasets/552zbvzwrk/1",
        cite="Mendeley Data 552zbvzwrk",
        files=[
            (
                "datasets.rar",
                "url:https://data.mendeley.com/public-files/datasets/552zbvzwrk/files/7bfa82ff-176a-444e-bee0-76aed641eb46/file_downloaded",
            )
        ],
    ),
    "cubs": dict(
        title="CUBS carotid",
        license="CC BY 4.0",
        page="https://data.mendeley.com/datasets/m7ndn58sv6/1",
        cite="Meiburger et al., Comput Biol Med 2022, doi:10.1016/j.compbiomed.2022.105333",
        files=[
            (
                "DATASET_CUBS_tech.zip",
                "url:https://data.mendeley.com/public-files/datasets/m7ndn58sv6/files/0265a178-164e-4d51-b4b4-355379fea00d/file_downloaded",
            )
        ],
    ),
    "luss": dict(
        title="LUSS lung (COVID phantom frames, Leeds)",
        license="CC BY 4.0",
        page="https://archive.researchdata.leeds.ac.uk/1263/",
        cite="McLaughlan et al. 2024, Leeds research data 1263",
        files=[("LUS_model.zip", "url:https://archive.researchdata.leeds.ac.uk/1263/3/LUS_model.zip")],
    ),
    "tn3k": dict(
        title="TN3K thyroid nodule",
        license="not stated (research use; check TRFE-Net repo)",
        page="https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation",
        cite="Gong et al., TRFE-Net, ISBI 2021 / CBM 2022",
        files=[("tn3k.zip", "gdrive_file:1reHyY5eTZ5uePXMVMzFOq5j3eFOSp50F")],
    ),
    "gist514": dict(
        title="GIST514-DB stomach GIST",
        license="CC BY-NC-SA 4.0",
        page="https://github.com/howardchina/query2",
        cite="Li et al., Query2 / GIST514-DB",
        files=[("gist514_folder", "gdrive_folder:1TG9Bq-OaKkMXV2s42f_oZJdoTOfIAZLi")],
    ),
    "mmotu": dict(
        title="MMOTU 2D ovarian tumor (zenodo mirror)",
        license="CC BY 4.0",
        page="https://zenodo.org/records/21128657",
        cite="Zhao et al., arXiv:2207.06799",
        files=[("MMOTU.zip", "url:https://zenodo.org/api/records/21128657/files/MMOTU.zip/content")],
    ),
    "busi": dict(
        title="BUSI breast (zenodo mirror)",
        license="CC BY 4.0",
        page="https://zenodo.org/records/21128640",
        cite="Al-Dhabyani et al., Data in Brief 2020, doi:10.1016/j.dib.2019.104863",
        files=[("BUSI.zip", "url:https://zenodo.org/api/records/21128640/files/BUSI.zip/content")],
    ),
    "m2us": dict(
        title="M2-US large-scale multi-domain multi-task ultrasound (train.zip)",
        license="CC BY 4.0",
        page="https://zenodo.org/records/23558392",
        cite="M2-US, zenodo 23558392",
        files=[("train.zip", "url:https://zenodo.org/api/records/23558392/files/train.zip/content")],
    ),
    "m2us_val": dict(
        title="M2-US val split",
        license="CC BY 4.0",
        page="https://zenodo.org/records/23558392",
        cite="M2-US, zenodo 23558392",
        files=[("val.zip", "url:https://zenodo.org/api/records/23558392/files/val.zip/content")],
    ),
    "m2us_test": dict(
        title="M2-US test split (kept only to record split; excluded from pool)",
        license="CC BY 4.0",
        page="https://zenodo.org/records/23558392",
        cite="M2-US, zenodo 23558392",
        files=[("test.zip", "url:https://zenodo.org/api/records/23558392/files/test.zip/content")],
    ),
    "pcosgen_train": dict(
        title="PCOSGen ovary train",
        license="CC BY 4.0",
        page="https://zenodo.org/records/14592001",
        cite="PCOSGen, zenodo 14592001",
        files=[
            (
                "updated train dataset.zip",
                "url:https://zenodo.org/api/records/14592001/files/updated%20train%20dataset.zip/content",
            )
        ],
    ),
    "pcosgen_test": dict(
        title="PCOSGen ovary test",
        license="CC BY 4.0",
        page="https://zenodo.org/records/14591782",
        cite="PCOSGen, zenodo 14591782",
        files=[
            (
                "updated test dataset.zip",
                "url:https://zenodo.org/api/records/14591782/files/updated%20test%20dataset.zip/content",
            )
        ],
    ),
    "focus": dict(
        title="FOCUS fetal four-chamber cardiac",
        license="CC BY 4.0",
        page="https://zenodo.org/records/14597550",
        cite="FOCUS, zenodo 14597550",
        files=[("FOCUS-dataset.zip", "url:https://zenodo.org/api/records/14597550/files/FOCUS-dataset.zip/content")],
    ),
    "fugc": dict(
        title="FUGC fetal cervical TVS",
        license="CC BY 4.0",
        page="https://zenodo.org/records/16893174",
        cite="FUGC 2025, zenodo 16893174",
        files=[
            ("FUGC (Dataset).zip", "url:https://zenodo.org/api/records/16893174/files/FUGC%20%28Dataset%29.zip/content")
        ],
    ),
    "lus_ab": dict(
        title="Lung ultrasound A/B lines (LungUS-AB)",
        license="MIT",
        page="https://zenodo.org/records/15582542",
        cite="Hliboky et al., zenodo 15582542",
        files=[
            (
                "LungUS-AB-v1.0.0.zip",
                "url:https://zenodo.org/api/records/15582542/files/cit-research/Lung-Ultrasound-A-B-lines-classification-v1.0.0.zip/content",
            )
        ],
    ),
    "cca_imt": dict(
        title="Common carotid artery IMT (Loizou, 100 imgs)",
        license="CC BY 4.0",
        page="https://zenodo.org/records/23098462",
        cite="Loizou et al., IEEE TUFFC 2009; zenodo 23098462",
        files=[
            ("100-IMT-ImagesCY.rar", "url:https://zenodo.org/api/records/23098462/files/100-IMT-ImagesCY.rar/content")
        ],
    ),
    "intrapartum_video": dict(
        title="Maternal-fetal intrapartum ultrasound videos (frames sampled)",
        license="CC BY 4.0",
        page="https://zenodo.org/records/17655183",
        cite="zenodo 17655183",
        files=[("DatasetV3.zip", "url:https://zenodo.org/api/records/17655183/files/DatasetV3.zip/content")],
    ),
}
SKIPPED = {
    "kidneyus": "requires registration form (Qualtrics) - gated",
    "nerveseg": "Kaggle competition - requires login",
    "camus": "humanheart-project / creatis - not verified as login-free (cardiac, test set used downstream)",
    "luminous": "Concordia - request form",
}
