print("Hello");
ph_no1 = str(input("input your mobile no.- \n"));
lis1=[];
for i in ph_no1 :
    lis1.append(i);
print(lis1)
flag= True;
while flag:
    if  len(ph_no1) == 10:
        print("all good");
        flag= False;

    else:
        ph_no1 = str(input("enter the correct no."));
        

