import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, args):
        super(TextCNN, self).__init__()
        self.args = args

        label_num = args.label_num  # 标签的个数
        filter_num = args.filter_num  # 卷积核的个数
        dropout = args.dropout
        # output_dim = args.output_dim

        filter_sizes_summary = [int(fsz) for fsz in args.filter_sizes_title.split(',')]
        filter_sizes_evaluate = [int(fsz) for fsz in args.filter_sizes_content.split(',')]

        self.convs_summary = nn.ModuleList([
            nn.Conv2d(in_channels=1,
                      out_channels=filter_num,
                      kernel_size=(fsz, 200))
            for fsz in filter_sizes_summary])

        self.convs_evaluate = nn.ModuleList([
            nn.Conv2d(in_channels=1,
                      out_channels=filter_num,
                      kernel_size=(fsz, 200))
            for fsz in filter_sizes_evaluate])

        self.dropout = nn.Dropout(dropout)

        self.linear = nn.Linear(len(filter_sizes_summary) * filter_num + len(filter_sizes_evaluate) * filter_num,
                                label_num)

    def forward(self, summary, evaluate):
        embedded_summary = summary.float().unsqueeze(1)  # embedded shape: [batch_size, 1, num_words, embedding_dim]
        embedded_evaluate = evaluate.float().unsqueeze(1)  # embedded shape: [batch_size, 1, num_words, embedding_dim]

        # Convolutions and poolings for summary
        conved_summary = [F.relu(conv(embedded_summary)).squeeze(3) for conv in
                        self.convs_summary]  # conved shape: [(batch_size, num_filters, n_words), ...]

        pooled_summary = [F.max_pool1d(conv, conv.shape[2]).squeeze(2) for conv in
                        conved_summary]  # pooled shape: [(batch_size, num_filters), ...]

        # Convolutions and poolings for evaluate
        conved_evaluate = [F.relu(conv(embedded_evaluate)).squeeze(3) for conv in
                          self.convs_evaluate]  # conved shape: [(batch_size, num_filters, n_words), ...]

        pooled_evaluate = [F.max_pool1d(conv, conv.shape[2]).squeeze(2) for conv in
                          conved_evaluate]  # pooled shape: [(batch_size, num_filters), ...]

        # Concatenate the pools and feed to the fully connected layer
        cat = self.dropout(torch.cat(pooled_summary + pooled_evaluate, dim=1))

        output = self.linear(cat)

        return output.squeeze(1)
