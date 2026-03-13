
import numpy as np
from workflow_preprocess import XMLtoDAG


class Scientific_Workflow:
    def __init__(self, name, n_jobs):
        self.name = name
        self.n_jobs = n_jobs

    def get_workflow(self):
   
        base_path = 'XML_Scientific_Workflow/'

       
        folder_mapping = {
            'CyberShake': 'CyberShake',
            'Epigenomics': 'Epigenomics',
            'Inspiral': 'LIGO',
            'Montage': 'Montage',
            'Sipht': 'SIPHT'
        }

   
        folder = folder_mapping.get(self.name)
        if not folder:
            return None 

        path = f"{base_path}{folder}/{self.name}_{self.n_jobs}.xml"
        return XMLtoDAG(path)

   