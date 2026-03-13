'''
用来预处理XML文件, 获得各类属性参数: 任务集合、依赖关系、任务数量、任务执行时间、任务的前驱节点、
任务的后继节点、任务的入口节点、任务的出口节点、任务的ranku值
'''

from xml.etree.ElementTree import ElementTree
import numpy as np
import re, math
import xml.dom.minidom
from random import choice
from parameter import args
import os
import random
print("Current working directory:", os.getcwd())
seed = 42

class XMLtoDAG():
    adag_tag = "{http://pegasus.isi.edu/schema/DAX}adag"
    job_tag = "{http://pegasus.isi.edu/schema/DAX}job"
    child_tag = "{http://pegasus.isi.edu/schema/DAX}child"
    parent_tag = "{http://pegasus.isi.edu/schema/DAX}parent"
    uses_tag = "{http://pegasus.isi.edu/schema/DAX}uses"

    def __init__(self, file):
        self.xmlFile = file
        filename = os.path.basename(file)  
        self.n_task = int(re.compile(r'\d+').findall(filename)[0])
        self.folder_path = os.path.dirname(file)
        
        random.seed(seed)
        self.task_security_authentication = [random.random() for _ in range(self.n_task)]
        self.task_security_confidentialit = [random.random() for _ in range(self.n_task)]
        self.task_security_integrity = [random.random() for _ in range(self.n_task)]
        # self.xmlFile = file
        # self.n_task = int(re.compile(r'\d+').findall(file)[0])
        self.dag = self.get_dag()  # 
        self.edge_num = self.get_edge_num()  #
        self.edges = self.get_edge_data()  # 
        self.task_type = np.zeros((self.n_task), dtype=int)  # 
        self.runtime = self.get_runtime()  # 
        self.inputfilesize = self.get_inputfilesize()  
        self.outputfilesize = self.get_outputfilesize() 
        self.privacy_security_level = self.get_privacy_security_level() 
        self.precursor = self.get_precursor() 
        self.successor = self.get_successor()  
        self.entry = self.find_entry()  
        self.exit = self.find_exit() 
        self.jobs = self.jobs() 
        
 
    def get_dag(self): 
        domtree = xml.dom.minidom.parse(self.xmlFile)
        collection = domtree.documentElement
        childrens = collection.getElementsByTagName("child")
        '''
        示例：
        <child ref="ID00000">
            <parent ref="ID00021"/>
            <parent ref="ID00012"/>
            <parent ref="ID00023"/>
            <parent ref="ID00010"/>
            <parent ref="ID00025"/>
            <parent ref="ID00006"/>
            <parent ref="ID00017"/>
            <parent ref="ID00027"/>
            <parent ref="ID00004"/>
            <parent ref="ID00015"/>
            <parent ref="ID00029"/>
            <parent ref="ID00008"/>
            <parent ref="ID00019"/>
        </child>
        '''
        dag = np.zeros((self.n_task, self.n_task))
        for child in childrens:
            child_id = child.getAttribute('ref') # child ref="ID00000"
            child_id = int(child_id[2:])  # ref ="00000" 
            # print('Child: ', child_id)
            parents = child.getElementsByTagName('parent') 
            for parent in parents:
                parent_id = parent.getAttribute('ref') # parent ref="ID00021"
                parent_id = int(parent_id[2:])  # ref ="00021"
                # print(parent_id)
                dag[parent_id, child_id] = 1
        return dag 


    def get_precursor(self): 
        precursor = [ [] for i in range(self.n_task) ]
        dag = self.get_dag()
        for in_node in range(self.n_task):
            for out_node in range(self.n_task):
                if(dag[in_node][out_node] == 1):
                    precursor[out_node].append(in_node)
        return precursor


    def get_successor(self):    
        successor = [ [] for i in range(self.n_task) ]
        dag = self.get_dag()
        for in_node in range(self.n_task):
            for out_node in range(self.n_task):
                if(dag[in_node][out_node] != 0):
                    successor[in_node].append(out_node)
        return successor

    def print_graph(self):  
        # print(self.dag)
        '''
        示例：[(2, 3), (2, 5), (2, 7), (2, 9), (2, 11), (3, 1), (3, 4), (4, 0), (5, 1), (5, 6), 
        (6, 0), (7, 1), (7, 8), (8, 0), (9, 1), (9, 10), (10, 0), (11, 1), (11, 12), (12, 0), 
        (13, 14), (13, 16), (13, 18), (13, 20), (13, 22), (13, 24), (13, 26), (13, 28), (14, 1),
          (14, 15), (15, 0), (16, 1), (16, 17), (17, 0), (18, 1), (18, 19), (19, 0), (20, 1), 
          (20, 21), (21, 0), (22, 1), (22, 23), (23, 0), (24, 1), (24, 25), (25, 0), (26, 1), 
          (26, 27), (27, 0), (28, 1), (28, 29), (29, 0)]
        '''
        edges = []
        for i in range(self.n_task):
            for j in range(self.n_task):
                if self.dag[i, j] != 0:
                    # print(i, ' -> ', j)
                    edge = (i, j)
                    edges.append(edge)
        # print(edges)
        return edges
    

    def get_edge_data(self):
        job_1 = [row for row in self.jobs() if row['id'] == 0]
        if job_1[0]['namespace'] == 'CyberShake':
            #with open('/home/user/hhy/PSW-DRL/XML_Scientific_Workflow/CyberShake/CyberShake_throughput.txt', 'r') as file:
            with open(f'{self.folder_path}/CyberShake_throughput.txt', 'r') as file: #
                text = file.read() #
            groups = text.split('\n\n') 
            number_arrays = [] 
            edges = np.zeros((self.n_task, self.n_task))
           
            for group in groups:
                numbers = group.strip().split(',')
                number_array = [int(num) for num in numbers]
                number_arrays.append(number_array)
            if self.n_task == 30:
                edge = number_arrays[0]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1         
                return edges
            elif self.n_task == 50:
                edge = number_arrays[1]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 100:
                edge = number_arrays[2]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 1000:
                edge = number_arrays[3]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
        
        elif job_1[0]['namespace'] == 'Genome':
            #with open('/home/user/hhy/PSW-DRL/XML_Scientific_Workflow/Epigenomics/Epigenomics_throughput.txt', 'r') as file:
            with open(f'{self.folder_path}/Epigenomics_throughput.txt', 'r') as file:
                text = file.read() 
            groups = text.split('\n\n') 
            number_arrays = [] 
            edges = np.zeros((self.n_task, self.n_task))
         
            for group in groups:
                numbers = group.strip().split(',')
                number_array = [int(num) for num in numbers]
                number_arrays.append(number_array)
            if self.n_task == 24:
                edge = number_arrays[0]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 47:
                edge = number_arrays[1]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 100:
                edge = number_arrays[2]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 997:
                edge = number_arrays[3]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            
        elif job_1[0]['namespace'] == 'LIGO':
            #with open('/home/user/hhy/PSW-DRL/XML_Scientific_Workflow/LIGO/Inspiral_throughput.txt', 'r') as file:
            with open(f'{self.folder_path}/Inspiral_throughput.txt', 'r') as file:
                text = file.read()
            groups = text.split('\n\n')
            number_arrays = [] 
            edges = np.zeros((self.n_task, self.n_task))
            for group in groups:
                numbers = group.strip().split(',')
                number_array = [int(num) for num in numbers]
                number_arrays.append(number_array)
            if self.n_task == 30:
                edge = number_arrays[0]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 50:
                edge = number_arrays[1]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 100:
                edge = number_arrays[2]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 1000:
                edge = number_arrays[3]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
        
        elif job_1[0]['namespace'] == 'Montage':
            #with open('/home/user/hhy/PSW-DRL/XML_Scientific_Workflow/Montage/Montage_throughput.txt', 'r') as file:
            with open(f'{self.folder_path}/Montage_throughput.txt', 'r') as file:
                text = file.read()
            groups = text.split('\n\n')
            number_arrays = [] 
            edges = np.zeros((self.n_task, self.n_task))
            for group in groups:
                numbers = group.strip().split(',')
                number_array = [int(num) for num in numbers]
                number_arrays.append(number_array)
            if self.n_task == 25:
                edge = number_arrays[0]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 50:
                edge = number_arrays[1]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 100:
                edge = number_arrays[2]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 1000:
                edge = number_arrays[3]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            
        elif job_1[0]['namespace'] == 'SIPHT':
            #with open('/home/user/hhy/PSW-DRL/XML_Scientific_Workflow/SIPHT/Sipht_throughput.txt', 'r') as file:
            with open(f'{self.folder_path}/Sipht_throughput.txt', 'r') as file:
                text = file.read()
            groups = text.split('\n\n')
            number_arrays = [] 
            edges = np.zeros((self.n_task, self.n_task))
            for group in groups:
                numbers = group.strip().split(',')
                number_array = [int(num) for num in numbers]
                number_arrays.append(number_array)
            if self.n_task == 29:
                edge = number_arrays[0]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 58:
                edge = number_arrays[1]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 97:
                edge = number_arrays[2]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges
            elif self.n_task == 968:
                edge = number_arrays[3]
                count = 0
                for i in range(self.n_task):
                    for j in range(self.n_task):
                        if self.dag[i, j] != 0:
                            edges[i, j] = edge[count]
                            count += 1 
                return edges


    def get_edge_num(self):
        edges_num = 0
        for i in range(self.n_task):
            for j in range(self.n_task):
                if self.dag[i, j] != 0:
                    edges_num += 1
        return edges_num


    def jobs(self):


        tree = ElementTree(file=self.xmlFile)
        root = tree.getroot()
        simple_jobs = []
        pattern = re.compile(r'\+?[1-9][0-9]*$|0$')  
        imagetypes = [200*1024*1024, 400*1024*1024, 1000*1024*1024, 2000*1024*1024]            
      
        for job in root.iter(tag=self.job_tag):
            input_size = []
            # print(len(job.findall(self.uses_tag)))
            for use in job.findall(self.uses_tag):
                if use.get('link')=='input':
                    use_input_file_size = int(use.get('size'))    # the usage files' size (unit: B)
                    # input_speed.append(round(use_file_size/(10*1024*1024),6))    # Network I/O bandwidth=10M/s
                    input_size.append(use_input_file_size)
                if use.get('link')=='output':
                    output_size = int(use.get('size'))
    
            Job_Privacy_Factor = args.privacy_factor
            job_index = int(pattern.findall(job.attrib['id'])[0])

            simple_job = {'id': int(pattern.findall(job.attrib['id'])[0]), 
                            'name': job.attrib['name'], 
                            'namespace': job.attrib['namespace'],
                            'runtime': float(job.attrib['runtime']),    
                            'inputfilesize': sum(input_size),    # the total size of a job:  * B
                            'outputfilesize': output_size,      # the output sie of a job: *B
                            'imagesize': choice(imagetypes),   # the image size of the containerized task
                        
                            'privacy_security_level': np.random.choice([1,2,3], p=[Job_Privacy_Factor,(1-Job_Privacy_Factor)/2, (1-Job_Privacy_Factor)/2]),
                            # 'security_authentication': random.random(),
                            # 'security_confidentiality': random.random(),
                            # 'security_integrity': random.random(),
                            'security_authentication': self.task_security_authentication[job_index],
                            'security_confidentiality': self.task_security_confidentialit[job_index],
                            'security_integrity': self.task_security_integrity[job_index],
                            #'privacy_security_level': random.randint(1,3),   
                          }
            simple_jobs.append(simple_job)
        '''
        示例：
        [{'id': 0, 'name': 'ZipPSA', 'namespace': 'CyberShake', 'runtime': 0.06, 'inputfilesize': 2808, 'outputfilesize': 172, 'imagesize': 2097152000}, 
        {'id': 1, 'name': 'ZipSeis', 'namespace': 'CyberShake', 'runtime': 0.08, 'inputfilesize': 312000, 'outputfilesize': 18657, 'imagesize': 1048576000},
        '''
        return simple_jobs
    

    def get_node(self, id):
        for job in self.jobs():
            # print(job)
            if id==job['id']:
                return job
            
 
    def types(self):  
        types = []
        res = []
        for job in self.jobs(): 
            types.append(job['name'])
        for i, type in enumerate({}.fromkeys(types).keys()):
            res.append(type)
        for i, type in enumerate(types):
            self.task_type[i]=res.index(type)
            # print(self.taskType[i])
        return res, self.task_type
   
    def typeRTimeDicts(self, types, jobs):  
        typeRTimeDict = {}
        for typ in types:
            lst = []
            for job in jobs:
                if job['name'] == typ:
                    lst.append(job['runtime'])
            print(typ, lst)
            typeRTimeDict[typ] = lst
        return typeRTimeDict
    

    def typeTTimeDicts(self, types, jobs):  # the set of transfer time for each type of jobs
        typTTimeDict = {}
        for typ in types:
            lst = []
            for job in jobs:
                if job['name'] == typ:
                    lst.append(job['transtime'])
            typTTimeDict[typ] = lst
        return typTTimeDict
    

    def transtime(self):
        transtime = np.zeros((self.n_task, self.n_task))
        for i in range(self.n_task):
            for j in range(self.n_task):
                if self.dag[i, j] != 0:
                    #transtime[i, j] = self.get_node(i)['transtime']
                    node = self.get_node(i)
                    # transtime[i, j] = [job['transtime'] for job in self.jobs() if job['id'] == node][0]
                    transtime[i, j] = 0.2
        return transtime


    def find_entry(self):
        entry = [0] * self.n_task
        precursor = self.get_precursor()
        for i in range(self.n_task):
            if(len(precursor[i]) == 0):
                    entry[i] = 1
        return entry

    def find_exit(self):
        exit = [0] * self.n_task
        successor = self.get_successor()
        for i in range(self.n_task):
            if(len(successor[i]) == 0):
                    exit[i] = 1
        return exit

  
    def add_virtual_entry(self):
    #def add_virtual_entry(self,jobs):
        virtual_entry = {'id': -1, 'name': 'virtual_entry', 'namespace': 'virtual_entry', 'runtime': 0, 'inputfilesize': 0, 'outputfilesize': 0, 'imagesize': 0}
        self.jobs.insert(0, virtual_entry)
        self.precursor.insert(0, [])
        self.successor.insert(0, [])
        for i in range(self.n_task):
    
            if(self.entry[i] == 1):
                self.precursor[i+1].append(virtual_entry['id'])
                self.successor[0].append(i)
       

    def add_virtual_exit(self):
        virtual_exit = {'id': -2, 'name': 'virtual_entry', 'namespace': 'virtual_entry', 'runtime': 0, 'inputfilesize': 0, 'outputfilesize': 0, 'imagesize': 0}
        self.jobs.append(virtual_exit)
        self.precursor.append([])
        self.successor.append([])
        for i in range(self.n_task):
     
            if(self.exit[i] == 1):
                self.successor[i+1].append(virtual_exit['id'])
                self.precursor[self.n_task + 1].append(i)
          
    def virtual_entry_index(self):
        for job in self.jobs():
            if job['name'] == 'virtual_entry':
                index = job['id']
                #return job['id']
                return index

    def dag(self):
        n_task = self.n_task
        runtime = [row['runtime'] for row in self.jobs()]
        transtime = self.transtime()
        precursor = self.get_precursor()
        successor = self.get_successor()
        entry = self.find_entry()
        exit = self.find_exit()
        
        return n_task, runtime, transtime, precursor, successor, entry, exit

    def get_runtime(self):
        runtime = [row['runtime'] for row in self.jobs()]
        return runtime

    def get_privacy_security_level(self):
        privacy_security_level = [row['privacy_security_level'] for row in self.jobs()]
        return privacy_security_level

    def get_inputfilesize(self):
        inputfilesize = [row['inputfilesize'] for row in self.jobs()]
        return inputfilesize

    def get_outputfilesize(self):
        outputfilesize = [row['outputfilesize'] for row in self.jobs()]
        return outputfilesize
    

    
